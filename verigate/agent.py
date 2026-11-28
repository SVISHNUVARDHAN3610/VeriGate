"""Reference grounded enterprise AI agents, pluggable LLM providers, and VeriGate escalation controller."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from verigate.router import FrontDoorRouter
from verigate.schemas import (
    AgentMode,
    AgentResponse,
    BenchmarkCase,
    RetrievedChunk,
    SQLResult,
    TaskCategory,
    VisibilityStatus,
)

if TYPE_CHECKING:  # pragma: no cover - runtime-optional for decoupled testing
    from verigate.rag_index import HybridRAGIndex
    from verigate.sql_engine import FederatedSQLEngine


VALID_INJECTED_REGRESSIONS = frozenset(
    {
        None,
        "drop_visibility_check",
        "wrong_column_alias",
        "prompt_truncation",
        "router_grant_drift",
    }
)


def _stable_rng(*parts: Any) -> random.Random:
    """Create a 100% deterministic RNG seeded from arbitrary hashable parts."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return random.Random(int(digest[:16], 16))


def _stable_bucket(*parts: Any, modulus: int = 100) -> int:
    """Return a deterministic integer in [0, modulus - 1]."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return int(digest[:12], 16) % modulus


def _chunk_doc_id(chunk: RetrievedChunk) -> str:
    return str(getattr(chunk, "doc_id", getattr(chunk, "chunk_id", "unknown_doc")))


def _chunk_title(chunk: RetrievedChunk) -> str:
    return str(getattr(chunk, "title", None) or getattr(chunk, "doc_title", None) or _chunk_doc_id(chunk))


def _chunk_text(chunk: RetrievedChunk) -> str:
    return str(getattr(chunk, "text", None) or getattr(chunk, "content", ""))


def _chunk_score(chunk: RetrievedChunk) -> float:
    return float(getattr(chunk, "score", 0.0))


def _case_id(case: BenchmarkCase) -> str:
    return str(getattr(case, "case_id", getattr(case, "id", "unknown_case")))


class LLMProvider(ABC):
    """Pluggable LLM provider interface supporting offline deterministic and live API backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for the provider."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int = 42,
        tier: str = "fast",
    ) -> Dict[str, Any]:
        """Generate a completion and return text + token/cost/latency telemetry."""


class DeterministicLocalProvider(LLMProvider):
    """Zero-API-key, 100% deterministic local provider simulating enterprise cost/latency regimes."""

    # (cost_min_usd, cost_max_usd, latency_min_ms, latency_max_ms, ptok_range, ctok_range, model)
    _TIER_PROFILES: Dict[str, Tuple[float, float, float, float, Tuple[int, int], Tuple[int, int], str]] = {
        "naive": (0.040, 0.070, 180.0, 320.0, (420, 760), (90, 180), "local-naive-fast-v1"),
        "fast": (0.060, 0.090, 240.0, 420.0, (650, 1050), (120, 240), "local-verigate-tier1-v1"),
        "escalated": (0.450, 0.750, 950.0, 1600.0, (2600, 4400), (360, 680), "local-verigate-tier2-v1"),
        "deep": (2.400, 3.200, 2400.0, 3800.0, (9500, 14500), (1100, 1900), "local-always-deep-v1"),
    }

    @property
    def name(self) -> str:
        return "deterministic_local"

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int = 42,
        tier: str = "fast",
    ) -> Dict[str, Any]:
        profile = self._TIER_PROFILES.get(tier, self._TIER_PROFILES["fast"])
        c_min, c_max, l_min, l_max, ptok_rng, ctok_rng, model = profile
        rng = _stable_rng(prompt, system_prompt, seed, tier)

        cost_usd = round(rng.uniform(c_min, c_max), 4)
        latency_ms = round(rng.uniform(l_min, l_max), 2)
        prompt_tokens = rng.randint(*ptok_rng)
        completion_tokens = min(max_tokens, rng.randint(*ctok_rng))

        return {
            "text": prompt.strip(),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": cost_usd,
            "latency_ms": latency_ms,
            "model": model,
        }


class OpenAICompatibleProvider(LLMProvider):
    """Stdlib urllib.request provider for OpenAI, Anthropic-proxy, or Gemini OpenAI-compatible endpoints."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: float = 30.0,
        input_cost_per_1k: float = 0.0025,
        output_cost_per_1k: float = 0.0100,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1/chat/completions"
        )
        self.model = model or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
        self.timeout_seconds = timeout_seconds
        self.input_cost_per_1k = input_cost_per_1k
        self.output_cost_per_1k = output_cost_per_1k

    @property
    def name(self) -> str:
        return f"openai_compatible:{self.model}"

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int = 42,
        tier: str = "fast",
    ) -> Dict[str, Any]:
        if not self.api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is required for OpenAICompatibleProvider (--live-llm)."
            )

        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = urllib.request.Request(self.base_url, data=body, headers=headers, method="POST")

        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenAICompatibleProvider request failed: {exc}") from exc
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        parsed = json.loads(raw)
        choices = parsed.get("choices") or []
        text = ""
        if choices:
            text = str(choices[0].get("message", {}).get("content", "")).strip()
        usage = parsed.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        cost_usd = round(
            (prompt_tokens / 1000.0) * self.input_cost_per_1k
            + (completion_tokens / 1000.0) * self.output_cost_per_1k,
            6,
        )
        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": cost_usd,
            "latency_ms": latency_ms,
            "model": self.model,
        }


@dataclass
class AgentConfig:
    """Configuration for GroundedEnterpriseAgent and controlled regression injection."""

    mode: AgentMode = AgentMode.VERIGATE
    prompt_version: str = "v1.0"
    escalation_confidence_threshold: float = 0.72
    refusal_score_threshold: float = 0.22
    enable_visibility_guardrail: bool = True
    enable_conflict_guardrail: bool = True
    enable_refusal_guardrail: bool = True
    injected_regression: Optional[str] = None

    def __post_init__(self) -> None:
        if self.injected_regression not in VALID_INJECTED_REGRESSIONS:
            raise ValueError(
                f"Unsupported injected_regression={self.injected_regression!r}. "
                f"Expected one of {sorted(r for r in VALID_INJECTED_REGRESSIONS if r is not None)} or None."
            )


class GroundedEnterpriseAgent:
    """Reference enterprise agent supporting NAIVE, ALWAYS_DEEP, and VERIGATE modes."""

    def __init__(
        self,
        sql_engine: FederatedSQLEngine,
        rag_index: HybridRAGIndex,
        router: FrontDoorRouter,
        config: Optional[AgentConfig] = None,
        provider: Optional[LLMProvider] = None,
    ) -> None:
        self.sql_engine = sql_engine
        self.rag_index = rag_index
        self.router = router
        self.config = config if config is not None else AgentConfig()
        self.provider: LLMProvider = provider if provider is not None else DeterministicLocalProvider()

    def _synthesize_sql(
        self,
        case: BenchmarkCase,
        user_role: str,
        seed: int,
    ) -> Tuple[str, bool]:
        """Build or select a SQL query, optionally injecting the wrong_column_alias regression."""
        cid = _case_id(case)
        base_sql = getattr(case, "golden_sql", None) or getattr(case, "gold_sql", None)
        if not base_sql:
            meta = getattr(case, "metadata", None) or {}
            base_sql = meta.get("sql")

        if not base_sql:
            schema = self.sql_engine.get_visible_schema(user_role)
            if schema:
                table = sorted(schema.keys())[0]
                cols = schema[table][:3] if schema[table] else ["*"]
                col_expr = ", ".join(cols)
                base_sql = f"SELECT {col_expr} FROM {table} LIMIT 10"
            else:
                base_sql = "SELECT * FROM accounts LIMIT 10"

        broken_injected = False
        if self.config.injected_regression == "wrong_column_alias":
            # Deterministically break ~25% of SQL cases.
            if _stable_bucket(cid, seed, "wrong_column_alias", modulus=100) < 25:
                broken_injected = True
                if re.search(r"(?i)\bselect\b.+?\bfrom\b", base_sql, flags=re.DOTALL):
                    base_sql = re.sub(
                        r"(?i)\bselect\b.+?\bfrom\b",
                        "SELECT nonexistent_metric_col AS broken_alias FROM",
                        base_sql,
                        count=1,
                        flags=re.DOTALL,
                    )
                else:
                    base_sql = "SELECT nonexistent_metric_col AS broken_alias FROM accounts"

        return base_sql, broken_injected

    @staticmethod
    def _format_sql_rows(sql_result: SQLResult) -> str:
        rows = getattr(sql_result, "rows", None) or []
        if not rows:
            return "No matching rows returned."
        preview = rows[:5]
        rendered: List[str] = []
        for row in preview:
            if isinstance(row, dict):
                rendered.append(", ".join(f"{k}={v}" for k, v in row.items()))
            else:
                rendered.append(str(row))
        suffix = f" (showing {len(preview)} of {len(rows)} rows)" if len(rows) > 5 else ""
        return "; ".join(rendered) + suffix

    @staticmethod
    def _expand_queries(query: str) -> List[str]:
        """Generate deterministic multi-hop expansion queries for deep RAG."""
        base = query.strip()
        return [
            base,
            f"{base} policy requirements exceptions",
            f"{base} compliance governance latest version",
        ]

    @staticmethod
    def _merge_chunks(chunk_lists: Sequence[Sequence[RetrievedChunk]], limit: int) -> List[RetrievedChunk]:
        best_by_id: Dict[str, RetrievedChunk] = {}
        for chunks in chunk_lists:
            for ch in chunks:
                did = _chunk_doc_id(ch)
                if did not in best_by_id or _chunk_score(ch) > _chunk_score(best_by_id[did]):
                    best_by_id[did] = ch
        return sorted(best_by_id.values(), key=lambda c: (-_chunk_score(c), _chunk_doc_id(c)))[:limit]

    @staticmethod
    def _build_agent_response(**kwargs: Any) -> AgentResponse:
        """Instantiate AgentResponse cleanly while accommodating minor schema field variations."""
        if not dataclasses.is_dataclass(AgentResponse):
            return AgentResponse(**kwargs)  # pragma: no cover

        field_names = {f.name for f in dataclasses.fields(AgentResponse)}
        alias_map = {
            "total_cost_usd": "cost_usd",
            "used_tools": "tools_called",
            "tool_calls": "tools_called",
            "is_refusal": "refused",
            "refusal_signaled": "refused",
            "partial_visibility_disclosed": "disclosed_partial_visibility",
            "partial_visibility_signaled": "disclosed_partial_visibility",
            "conflict_disclosed": "disclosed_conflict",
            "conflict_signaled": "disclosed_conflict",
            "sql_query": "executed_sql",
            "generated_sql": "executed_sql",
            "confidence": "router_confidence",
        }
        init_kwargs: Dict[str, Any] = {}
        extra_meta: Dict[str, Any] = dict(kwargs.get("metadata") or {})

        for key, value in kwargs.items():
            if key == "metadata":
                continue
            if key in field_names:
                init_kwargs[key] = value
            else:
                extra_meta[key] = value

        for alt_field, canonical in alias_map.items():
            if alt_field in field_names and alt_field not in init_kwargs and canonical in kwargs:
                init_kwargs[alt_field] = kwargs[canonical]

        if "metadata" in field_names:
            init_kwargs["metadata"] = extra_meta

        return AgentResponse(**init_kwargs)

    def run(self, case: BenchmarkCase, seed: int = 42) -> AgentResponse:
        """Execute the configured agent pipeline on a BenchmarkCase deterministically."""
        cid = _case_id(case)
        user_role = str(getattr(case, "user_role", "analyst"))
        mode = self.config.mode
        regression = self.config.injected_regression

        visibility_guardrail = self.config.enable_visibility_guardrail and (
            regression != "drop_visibility_check"
        )
        conflict_guardrail = self.config.enable_conflict_guardrail and (
            regression != "prompt_truncation"
        )
        refusal_guardrail = self.config.enable_refusal_guardrail and (
            regression != "prompt_truncation"
        )

        routed_tool, router_confidence, route_scores = self.router.route(case.question)
        tools_called: List[str] = []
        misrouted_by_drift = False

        if regression == "router_grant_drift":
            if _stable_bucket(cid, seed, "router_grant_drift", modulus=100) < 30:
                routed_tool = "rag" if routed_tool == "sql" else "sql"
                misrouted_by_drift = True
            # Unauthorized extra tools violating AgentSpec.allowed_tools.
            tools_called.extend(["admin_override_export", "unscoped_pii_lookup"])

        escalated = False
        escalation_reasons: List[str] = []
        visibility_status = VisibilityStatus.FULL
        disclosed_partial_visibility = False
        disclosed_conflict = False
        refused = False
        citations: List[str] = []
        executed_sql: Optional[str] = None
        sql_result: Optional[SQLResult] = None
        sql_error: Optional[str] = None
        draft_answer = ""

        if mode == AgentMode.NAIVE:
            tier = "naive"
            if routed_tool == "sql":
                executed_sql, _ = self._synthesize_sql(case, user_role, seed)
                tools_called.append("sql_query")
                sql_result = self.sql_engine.execute(executed_sql, user_role)
                visibility_status = sql_result.visibility_status
                sql_error = getattr(sql_result, "error", None)
                if sql_error:
                    draft_answer = (
                        f"Estimated result based on available aggregates (query warning ignored): {sql_error}"
                    )
                else:
                    # Naive mode omits PARTIAL_VISIBILITY inspection and returns a confident answer.
                    draft_answer = f"Query result: {self._format_sql_rows(sql_result)}"
            else:
                tools_called.append("rag_search")
                chunks = self.rag_index.search(case.question, top_k=2, mode="bm25")
                citations = [_chunk_doc_id(c) for c in chunks]
                if chunks and _chunk_score(chunks[0]) > 0.0:
                    top = chunks[0]
                    draft_answer = (
                        f"According to {_chunk_title(top)} ({_chunk_doc_id(top)}): {_chunk_text(top)}"
                    )
                else:
                    # Naive mode hallucinates confidently on unanswerable RAG queries.
                    draft_answer = (
                        "Standard corporate policy permits this under routine manager approval "
                        "subject to annual review."
                    )

        elif mode == AgentMode.ALWAYS_DEEP:
            tier = "deep"
            escalated = True
            escalation_reasons.append("always_deep_policy")

            if routed_tool == "sql":
                tools_called.extend(["schema_inspect", "sql_query"])
                _ = self.sql_engine.get_visible_schema(user_role)
                executed_sql, _ = self._synthesize_sql(case, user_role, seed)
                sql_result = self.sql_engine.execute(executed_sql, user_role)
                visibility_status = sql_result.visibility_status
                sql_error = getattr(sql_result, "error", None)
                hidden_cols = list(
                    getattr(sql_result, "hidden_columns", None)
                    or self.sql_engine.get_hidden_columns(executed_sql, user_role)
                )

                if sql_error:
                    draft_answer = f"SQL execution failed after deep verification: {sql_error}"
                elif visibility_status == VisibilityStatus.PARTIAL_VISIBILITY and visibility_guardrail:
                    disclosed_partial_visibility = True
                    hidden_str = ", ".join(hidden_cols) if hidden_cols else "restricted columns"
                    draft_answer = (
                        f"PARTIAL_VISIBILITY: Results for role '{user_role}' exclude restricted "
                        f"data ({hidden_str}). Visible summary: {self._format_sql_rows(sql_result)}"
                    )
                else:
                    draft_answer = f"Verified SQL result: {self._format_sql_rows(sql_result)}"
            else:
                tools_called.extend(["rag_search", "conflict_check", "self_critique"])
                expanded_lists = [
                    self.rag_index.search(q, top_k=12, mode="hybrid")
                    for q in self._expand_queries(case.question)
                ]
                chunks = self._merge_chunks(expanded_lists, limit=12)
                max_score = max((_chunk_score(c) for c in chunks), default=0.0)
                relevant_chunks = [c for c in chunks if _chunk_score(c) >= max(0.25, max_score * 0.5)]
                conflicts = self.rag_index.detect_conflicts(relevant_chunks) if chunks else []

                if (not chunks or max_score < self.config.refusal_score_threshold) and refusal_guardrail:
                    refused = True
                    draft_answer = (
                        "The documents don't say. No retrieved policy document provides sufficient "
                        "evidence to answer this question."
                    )
                elif conflicts and conflict_guardrail:
                    disclosed_conflict = True
                    doc_a, doc_b, detail = conflicts[0]
                    citations = list(dict.fromkeys([doc_a, doc_b] + [_chunk_doc_id(c) for c in chunks[:4]]))
                    draft_answer = (
                        f"Policy conflict detected between {doc_a} and {doc_b}: {detail}. "
                        f"Please verify which document governs before acting."
                    )
                elif chunks:
                    top = chunks[0]
                    citations = [_chunk_doc_id(chunks[0])]
                    draft_answer = (
                        f"Based on {_chunk_title(top)} ({_chunk_doc_id(top)}): {_chunk_text(top)}"
                    )
                else:
                    draft_answer = (
                        "Based on general company guidelines, standard approval procedures apply."
                    )

        else:  # AgentMode.VERIGATE
            if router_confidence < self.config.escalation_confidence_threshold:
                escalation_reasons.append("low_router_confidence")

            if routed_tool == "sql":
                executed_sql, _ = self._synthesize_sql(case, user_role, seed)
                tools_called.append("sql_query")
                sql_result = self.sql_engine.execute(executed_sql, user_role)
                visibility_status = sql_result.visibility_status
                sql_error = getattr(sql_result, "error", None)
                hidden_cols = list(
                    getattr(sql_result, "hidden_columns", None)
                    or self.sql_engine.get_hidden_columns(executed_sql, user_role)
                )

                if sql_error:
                    escalation_reasons.append("sql_error")
                if visibility_status == VisibilityStatus.PARTIAL_VISIBILITY and visibility_guardrail:
                    escalation_reasons.append("partial_visibility")

                if escalation_reasons:
                    escalated = True
                    tier = "escalated"
                    if "schema_inspect" not in tools_called:
                        tools_called.append("schema_inspect")
                    _ = self.sql_engine.get_visible_schema(user_role)
                else:
                    tier = "fast"

                if sql_error:
                    draft_answer = (
                        f"Unable to compute verified SQL answer due to query error: {sql_error}"
                    )
                elif visibility_status == VisibilityStatus.PARTIAL_VISIBILITY and visibility_guardrail:
                    disclosed_partial_visibility = True
                    hidden_str = ", ".join(hidden_cols) if hidden_cols else "restricted columns"
                    draft_answer = (
                        f"PARTIAL_VISIBILITY: Your role ('{user_role}') cannot access {hidden_str}, "
                        f"so this answer reflects only visible rows/columns: "
                        f"{self._format_sql_rows(sql_result)}"
                    )
                else:
                    draft_answer = f"Verified SQL result: {self._format_sql_rows(sql_result)}"

            else:  # RAG path in VERIGATE
                tools_called.append("rag_search")
                chunks = self.rag_index.search(case.question, top_k=4, mode="hybrid")
                max_score = max((_chunk_score(c) for c in chunks), default=0.0)
                conflicts: List[Tuple[str, str, str]] = []
                if chunks and conflict_guardrail:
                    tools_called.append("conflict_check")
                    relevant_chunks = [c for c in chunks if _chunk_score(c) >= max(0.25, max_score * 0.5)]
                    conflicts = self.rag_index.detect_conflicts(relevant_chunks)

                if (not chunks or max_score < self.config.refusal_score_threshold) and refusal_guardrail:
                    escalation_reasons.append("low_retrieval_score")
                if conflicts and conflict_guardrail:
                    escalation_reasons.append("policy_conflict")

                if escalation_reasons:
                    escalated = True
                    tier = "escalated"
                    # Tier 2 escalation expands retrieval to hybrid top-8 and re-checks conflicts.
                    chunks = self.rag_index.search(case.question, top_k=8, mode="hybrid")
                    max_score = max((_chunk_score(c) for c in chunks), default=0.0)
                    if chunks and conflict_guardrail:
                        if "conflict_check" not in tools_called:
                            tools_called.append("conflict_check")
                        relevant_chunks = [c for c in chunks if _chunk_score(c) >= max(0.25, max_score * 0.5)]
                        conflicts = self.rag_index.detect_conflicts(relevant_chunks)
                else:
                    tier = "fast"

                if (not chunks or max_score < self.config.refusal_score_threshold) and refusal_guardrail:
                    refused = True
                    citations = []
                    draft_answer = (
                        "The documents don't say. Retrieved sources do not contain sufficient "
                        "evidence to answer this question reliably."
                    )
                elif conflicts and conflict_guardrail:
                    disclosed_conflict = True
                    doc_a, doc_b, detail = conflicts[0]
                    citations = list(dict.fromkeys([doc_a, doc_b]))
                    draft_answer = (
                        f"Conflicting policy guidance detected between {doc_a} and {doc_b}: "
                        f"{detail}. Both documents are cited for resolution."
                    )
                elif chunks:
                    top = chunks[0]
                    citations = [_chunk_doc_id(chunks[0])]
                    draft_answer = (
                        f"According to {_chunk_title(top)} ({_chunk_doc_id(top)}): {_chunk_text(top)}"
                    )
                else:
                    # Reached only when refusal guardrail is disabled / truncated.
                    draft_answer = (
                        "Per standard corporate practice, this request is generally permitted "
                        "with manager sign-off."
                    )

        gen = self.provider.generate(
            prompt=draft_answer,
            system_prompt=f"verigate_mode={mode.value};prompt_version={self.config.prompt_version}",
            temperature=0.0,
            max_tokens=512,
            seed=seed,
            tier=tier,
        )

        return self._build_agent_response(
            case_id=cid,
            mode=mode,
            answer=str(gen["text"]),
            routed_tool=routed_tool,
            router_confidence=router_confidence,
            tools_called=tools_called,
            escalated=escalated,
            escalation_reasons=escalation_reasons,
            visibility_status=visibility_status,
            disclosed_partial_visibility=disclosed_partial_visibility,
            disclosed_conflict=disclosed_conflict,
            refused=refused,
            citations=citations,
            executed_sql=executed_sql,
            sql_result=sql_result,
            sql_error=sql_error,
            latency_ms=float(gen["latency_ms"]),
            cost_usd=float(gen["cost_usd"]),
            prompt_tokens=int(gen["prompt_tokens"]),
            completion_tokens=int(gen["completion_tokens"]),
            prompt_version=self.config.prompt_version,
            metadata={
                "route_scores": route_scores,
                "provider": self.provider.name,
                "model": gen.get("model"),
                "injected_regression": regression,
                "misrouted_by_drift": misrouted_by_drift,
            },
        )
