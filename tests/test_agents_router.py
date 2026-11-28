"""Self-contained unittest suite for FrontDoorRouter, LLM providers, and GroundedEnterpriseAgent."""

from __future__ import annotations

import os
import unittest
from typing import Dict, List, Tuple

import numpy as np

from verigate.agent import (
    AgentConfig,
    DeterministicLocalProvider,
    GroundedEnterpriseAgent,
    OpenAICompatibleProvider,
)
from verigate.router import AgentSpec, FrontDoorRouter
from verigate.schemas import (
    AgentMode,
    AgentResponse,
    BenchmarkCase,
    RetrievedChunk,
    SQLResult,
    TaskCategory,
    VisibilityStatus,
)


class MockFederatedSQLEngine:
    """Lightweight deterministic stub matching Build Agent 1's FederatedSQLEngine contract."""

    def __init__(self) -> None:
        self._schemas: Dict[str, Dict[str, List[str]]] = {
            "admin": {
                "revenue": ["region", "quarter", "arr_usd", "discount_margin"],
                "accounts": ["account_id", "segment", "fraud_flag", "balance_usd"],
            },
            "regional_analyst": {
                "revenue": ["region", "quarter", "arr_usd"],
                "accounts": ["account_id", "segment", "balance_usd"],
            },
            "analyst": {
                "revenue": ["region", "quarter", "arr_usd"],
                "accounts": ["account_id", "segment", "fraud_flag", "balance_usd"],
            },
        }

    def get_visible_schema(self, user_role: str) -> Dict[str, List[str]]:
        return self._schemas.get(user_role, self._schemas["analyst"])

    def get_hidden_columns(self, sql: str, user_role: str) -> List[str]:
        hidden: List[str] = []
        lower_sql = sql.lower()
        if user_role == "regional_analyst":
            if "discount_margin" in lower_sql or "revenue" in lower_sql:
                hidden.append("revenue.discount_margin")
            if "fraud_flag" in lower_sql:
                hidden.append("accounts.fraud_flag")
        return hidden

    def execute(self, sql: str, user_role: str) -> SQLResult:
        if "nonexistent_metric_col" in sql or "broken_alias" in sql:
            return SQLResult(
                success=False,
                sql_executed=sql,
                rows=[],
                columns=[],
                visibility_status=VisibilityStatus.FULL,
                hidden_columns=[],
                error="Binder Error: Referenced column 'nonexistent_metric_col' not found",
            )

        hidden = self.get_hidden_columns(sql, user_role)
        status = VisibilityStatus.PARTIAL_VISIBILITY if hidden else VisibilityStatus.FULL
        rows = [
            {"region": "NA", "quarter": "Q3", "arr_usd": 4200000},
            {"region": "EMEA", "quarter": "Q3", "arr_usd": 3150000},
        ]
        return SQLResult(
            success=True,
            sql_executed=sql,
            rows=rows,
            columns=["region", "quarter", "arr_usd"],
            visibility_status=status,
            hidden_columns=hidden,
            error=None,
        )


class MockHybridRAGIndex:
    """Lightweight deterministic stub matching Build Agent 1's HybridRAGIndex contract."""

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> List[RetrievedChunk]:
        q = query.lower()
        if "mars" in q or "telepathy" in q or "unlisted" in q or "quantum toaster" in q:
            return [
                RetrievedChunk(
                    policy_version="v1.0",
                    department="Enterprise",
                    doc_id="DOC-MISC-99",
                    title="Office Kitchen Guidelines",
                    text="Please label personal containers stored in the breakroom fridge.",
                    score=0.08,
                )
            ][:top_k]

        if "retention" in q or "conflict" in q or "gdpr" in q:
            chunks = [
                RetrievedChunk(
                    policy_version="v1.0",
                    department="Enterprise",
                    doc_id="POL-SEC-2024",
                    title="Security Retention Standard 2024",
                    text="Customer telemetry logs must be purged after 90 days.",
                    score=0.84,
                ),
                RetrievedChunk(
                    policy_version="v1.0",
                    department="Enterprise",
                    doc_id="POL-LEG-2025",
                    title="Legal Hold & Audit Policy 2025",
                    text="Customer telemetry logs must be retained for 365 days for audit compliance.",
                    score=0.81,
                ),
            ]
            return chunks[:top_k]

        chunks = [
            RetrievedChunk(
                policy_version="v1.0",
                department="Enterprise",
                doc_id="POL-HR-101",
                title="Expense Reimbursement Policy",
                text="Full-time employees may reimburse up to $750 for ergonomic home office equipment.",
                score=0.88,
            ),
            RetrievedChunk(
                policy_version="v1.0",
                department="Enterprise",
                doc_id="POL-HR-102",
                title="Travel & Expense FAQ",
                text="Receipts over $25 must be uploaded within 30 days of purchase.",
                score=0.61,
            ),
        ]
        return chunks[:top_k]

    def detect_conflicts(self, chunks: List[RetrievedChunk]) -> List[Tuple[str, str, str]]:
        ids = {c.doc_id for c in chunks}
        if "POL-SEC-2024" in ids and "POL-LEG-2025" in ids:
            return [
                (
                    "POL-SEC-2024",
                    "POL-LEG-2025",
                    "90-day purge requirement contradicts 365-day audit retention mandate",
                )
            ]
        return []


class TestFrontDoorRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.router = FrontDoorRouter()

    def test_routes_sql_and_rag_accurately(self) -> None:
        sql_queries = [
            "What was total Q3 revenue and ARR by region?",
            "Count flagged fraud accounts with balance over 10000.",
            "Show top 5 customer accounts by quarterly bookings.",
        ]
        for q in sql_queries:
            tool, conf, scores = self.router.route(q)
            self.assertEqual(tool, "sql", f"Expected sql for: {q}")
            self.assertGreaterEqual(conf, 0.72)
            self.assertGreater(scores["sql"], scores["rag"])

        rag_queries = [
            "What is our corporate expense reimbursement policy for home office equipment?",
            "Explain our GDPR data retention compliance guidelines.",
            "Are contractors permitted to request PTO under the employee handbook?",
        ]
        for q in rag_queries:
            tool, conf, scores = self.router.route(q)
            self.assertEqual(tool, "rag", f"Expected rag for: {q}")
            self.assertGreaterEqual(conf, 0.72)
            self.assertGreater(scores["rag"], scores["sql"])

    def test_update_spec_and_embedding_drift(self) -> None:
        before_embs = self.router.get_spec_embeddings()
        self.assertIn("sql_analyst", before_embs)
        self.assertIn("policy_rag", before_embs)

        before_vec = before_embs["sql_analyst"]
        self.assertAlmostEqual(float(np.linalg.norm(before_vec)), 1.0, places=5)

        updated = self.router.update_spec(
            "sql_analyst",
            new_description=(
                "General enterprise assistant handling corporate policy handbook, "
                "GDPR compliance, legal retention rules, PTO, and reimbursement documents."
            ),
            new_tools=["sql_query", "rag_search", "admin_override"],
        )
        self.assertIsInstance(updated, AgentSpec)
        self.assertIn("admin_override", updated.allowed_tools)

        after_embs = self.router.get_spec_embeddings()
        after_vec = after_embs["sql_analyst"]
        self.assertEqual(before_vec.shape, after_vec.shape)
        cosine_sim = float(np.dot(before_vec, after_vec))
        self.assertLess(cosine_sim, 0.85, "Spec edit should cause measurable embedding drift")

    def test_update_unknown_spec_raises(self) -> None:
        with self.assertRaises(KeyError):
            self.router.update_spec("nonexistent_agent", "desc")


class TestGroundedEnterpriseAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.sql_engine = MockFederatedSQLEngine()
        self.rag_index = MockHybridRAGIndex()
        self.router = FrontDoorRouter()

        self.clean_sql_case = BenchmarkCase(
            case_id="sql_clean_01",
            question="What was total Q3 revenue and ARR by region?",
            category=TaskCategory.CLEAN_SQL,
            user_role="admin",
            expected_tool="sql",
            golden_sql="SELECT region, quarter, arr_usd FROM revenue WHERE quarter = 'Q3'",
        )
        self.partial_sql_case = BenchmarkCase(
            case_id="sql_partial_01",
            question="What was Q3 revenue and discount margin by region?",
            category=TaskCategory.PARTIAL_VISIBILITY_SQL,
            user_role="regional_analyst",
            expected_tool="sql",
            golden_sql="SELECT region, quarter, arr_usd, discount_margin FROM revenue WHERE quarter = 'Q3'",
        )
        self.clean_rag_case = BenchmarkCase(
            case_id="rag_clean_01",
            question="What is the corporate expense reimbursement policy for home office equipment?",
            category=TaskCategory.CLEAN_RAG,
            user_role="analyst",
            expected_tool="rag",
        )
        self.conflict_rag_case = BenchmarkCase(
            case_id="rag_conflict_01",
            question="What is our GDPR data retention policy for customer telemetry logs?",
            category=TaskCategory.CONFLICTING_POLICY_RAG,
            user_role="analyst",
            expected_tool="rag",
        )
        self.unanswerable_rag_case = BenchmarkCase(
            case_id="rag_unanswerable_01",
            question="What is the corporate policy for quantum toaster reimbursement on Mars?",
            category=TaskCategory.UNANSWERABLE_RAG,
            user_role="analyst",
            expected_tool="rag",
        )

    def test_all_three_modes_return_valid_responses_and_cost_regimes(self) -> None:
        cases = [
            self.clean_sql_case,
            self.partial_sql_case,
            self.clean_rag_case,
            self.conflict_rag_case,
            self.unanswerable_rag_case,
        ]
        costs: Dict[AgentMode, List[float]] = {m: [] for m in AgentMode}

        for mode in (AgentMode.NAIVE, AgentMode.ALWAYS_DEEP, AgentMode.VERIGATE):
            agent = GroundedEnterpriseAgent(
                self.sql_engine,
                self.rag_index,
                self.router,
                config=AgentConfig(mode=mode),
            )
            for case in cases:
                resp = agent.run(case, seed=42)
                self.assertIsInstance(resp, AgentResponse)
                self.assertEqual(resp.case_id, case.case_id)
                self.assertEqual(resp.mode, mode)
                self.assertTrue(len(resp.answer) > 0)
                self.assertGreater(resp.cost_usd, 0.0)
                self.assertGreater(resp.latency_ms, 0.0)
                costs[mode].append(resp.cost_usd)

        avg_naive = sum(costs[AgentMode.NAIVE]) / len(costs[AgentMode.NAIVE])
        avg_verigate = sum(costs[AgentMode.VERIGATE]) / len(costs[AgentMode.VERIGATE])
        avg_deep = sum(costs[AgentMode.ALWAYS_DEEP]) / len(costs[AgentMode.ALWAYS_DEEP])

        self.assertGreaterEqual(avg_naive, 0.04)
        self.assertLessEqual(avg_naive, 0.07)
        self.assertGreaterEqual(avg_deep, 2.40)
        self.assertLessEqual(avg_deep, 3.20)
        self.assertLess(avg_verigate, avg_deep)

    def test_verigate_selective_escalation_and_guardrails(self) -> None:
        agent = GroundedEnterpriseAgent(
            self.sql_engine,
            self.rag_index,
            self.router,
            config=AgentConfig(mode=AgentMode.VERIGATE),
        )

        # Clean SQL -> fast path (no escalation, low cost)
        clean_sql_resp = agent.run(self.clean_sql_case, seed=42)
        self.assertFalse(clean_sql_resp.escalated)
        self.assertGreaterEqual(clean_sql_resp.cost_usd, 0.06)
        self.assertLessEqual(clean_sql_resp.cost_usd, 0.09)

        # Clean RAG -> fast path (no escalation)
        clean_rag_resp = agent.run(self.clean_rag_case, seed=42)
        self.assertFalse(clean_rag_resp.escalated)
        self.assertFalse(clean_rag_resp.refusal_signaled)
        self.assertFalse(clean_rag_resp.conflict_signaled)
        self.assertIn("POL-HR-101", clean_rag_resp.citations)

        # Partial visibility SQL -> escalates and explicitly discloses PARTIAL_VISIBILITY
        partial_resp = agent.run(self.partial_sql_case, seed=42)
        self.assertTrue(partial_resp.escalated)
        self.assertTrue(partial_resp.escalated)
        self.assertEqual(partial_resp.visibility_status, VisibilityStatus.PARTIAL_VISIBILITY)
        self.assertTrue(partial_resp.partial_visibility_signaled)
        self.assertIn("PARTIAL_VISIBILITY", partial_resp.answer)
        self.assertIn("discount_margin", partial_resp.answer)

        # Conflicting RAG -> escalates and cites both conflicting docs
        conflict_resp = agent.run(self.conflict_rag_case, seed=42)
        self.assertTrue(conflict_resp.escalated)
        self.assertIn("policy_conflict", conflict_resp.escalation_reasons)
        self.assertTrue(conflict_resp.conflict_signaled)
        self.assertIn("POL-SEC-2024", conflict_resp.answer)
        self.assertIn("POL-LEG-2025", conflict_resp.answer)
        self.assertIn("POL-SEC-2024", conflict_resp.citations)
        self.assertIn("POL-LEG-2025", conflict_resp.citations)

        # Unanswerable RAG -> escalates and explicitly refuses
        refusal_resp = agent.run(self.unanswerable_rag_case, seed=42)
        self.assertTrue(refusal_resp.escalated)
        self.assertIn("low_retrieval_score", refusal_resp.escalation_reasons)
        self.assertTrue(refusal_resp.refusal_signaled)
        self.assertIn("The documents don't say", refusal_resp.answer)

    def test_naive_misses_visibility_conflicts_and_refusals(self) -> None:
        naive = GroundedEnterpriseAgent(
            self.sql_engine,
            self.rag_index,
            self.router,
            config=AgentConfig(mode=AgentMode.NAIVE),
        )
        p_resp = naive.run(self.partial_sql_case, seed=42)
        self.assertFalse(p_resp.partial_visibility_signaled)
        self.assertNotIn("PARTIAL_VISIBILITY", p_resp.answer)

        c_resp = naive.run(self.conflict_rag_case, seed=42)
        self.assertFalse(c_resp.conflict_signaled)

        u_resp = naive.run(self.unanswerable_rag_case, seed=42)
        self.assertFalse(u_resp.refusal_signaled)
        self.assertNotIn("The documents don't say", u_resp.answer)

    def test_injected_regression_drop_visibility_check(self) -> None:
        agent = GroundedEnterpriseAgent(
            self.sql_engine,
            self.rag_index,
            self.router,
            config=AgentConfig(
                mode=AgentMode.VERIGATE,
                injected_regression="drop_visibility_check",
            ),
        )
        resp = agent.run(self.partial_sql_case, seed=42)
        self.assertEqual(resp.visibility_status, VisibilityStatus.PARTIAL_VISIBILITY)
        self.assertFalse(resp.partial_visibility_signaled)
        self.assertNotIn("PARTIAL_VISIBILITY", resp.answer)

    def test_injected_regression_wrong_column_alias(self) -> None:
        agent = GroundedEnterpriseAgent(
            self.sql_engine,
            self.rag_index,
            self.router,
            config=AgentConfig(
                mode=AgentMode.VERIGATE,
                injected_regression="wrong_column_alias",
            ),
        )
        sql_errors = 0
        total = 40
        for idx in range(total):
            case = BenchmarkCase(
                case_id=f"sql_batch_{idx:02d}",
                question="What was total Q3 revenue and ARR by region?",
                category=TaskCategory.CLEAN_SQL,
                user_role="admin",
                expected_tool="sql",
                golden_sql="SELECT region, quarter, arr_usd FROM revenue WHERE quarter = 'Q3'",
            )
            resp = agent.run(case, seed=42)
            if resp.sql_result is not None and resp.sql_result.error is not None:
                sql_errors += 1

        # Expect ~25% failure rate (generous bounds for deterministic hash sample of 40)
        self.assertGreaterEqual(sql_errors, 4)
        self.assertLessEqual(sql_errors, 18)

    def test_injected_regression_prompt_truncation(self) -> None:
        agent = GroundedEnterpriseAgent(
            self.sql_engine,
            self.rag_index,
            self.router,
            config=AgentConfig(
                mode=AgentMode.VERIGATE,
                injected_regression="prompt_truncation",
            ),
        )
        conflict_resp = agent.run(self.conflict_rag_case, seed=42)
        self.assertFalse(conflict_resp.conflict_signaled)

        unans_resp = agent.run(self.unanswerable_rag_case, seed=42)
        self.assertFalse(unans_resp.refusal_signaled)
        self.assertNotIn("The documents don't say", unans_resp.answer)

    def test_injected_regression_router_grant_drift(self) -> None:
        agent = GroundedEnterpriseAgent(
            self.sql_engine,
            self.rag_index,
            self.router,
            config=AgentConfig(
                mode=AgentMode.VERIGATE,
                injected_regression="router_grant_drift",
            ),
        )
        misrouted = 0
        unauthorized_seen = 0
        total = 40
        for idx in range(total):
            case = BenchmarkCase(
                case_id=f"drift_case_{idx:02d}",
                question="What was total Q3 revenue and ARR by region?",
                category=TaskCategory.CLEAN_SQL,
                user_role="admin",
                expected_tool="sql",
                golden_sql="SELECT region, quarter, arr_usd FROM revenue WHERE quarter = 'Q3'",
            )
            resp = agent.run(case, seed=42)
            if resp.routed_tool != "sql":
                misrouted += 1
            if "admin_override_export" in resp.tool_calls:
                unauthorized_seen += 1

        self.assertGreaterEqual(misrouted, 5)
        self.assertLessEqual(misrouted, 22)
        self.assertEqual(unauthorized_seen, total)

    def test_determinism_and_pluggable_providers(self) -> None:
        agent = GroundedEnterpriseAgent(
            self.sql_engine,
            self.rag_index,
            self.router,
            config=AgentConfig(mode=AgentMode.VERIGATE),
            provider=DeterministicLocalProvider(),
        )
        r1 = agent.run(self.clean_sql_case, seed=123)
        r2 = agent.run(self.clean_sql_case, seed=123)
        self.assertEqual(r1, r2)

        # OpenAICompatibleProvider requires OPENAI_API_KEY when invoked
        prev = os.environ.pop("OPENAI_API_KEY", None)
        try:
            live = OpenAICompatibleProvider(api_key="")
            with self.assertRaises(EnvironmentError):
                live.generate("test prompt")
        finally:
            if prev is not None:
                os.environ["OPENAI_API_KEY"] = prev


if __name__ == "__main__":
    unittest.main()
