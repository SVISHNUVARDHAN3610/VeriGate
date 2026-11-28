"""Deterministic verifiers for SQL equivalence, partial visibility, and RAG grounding."""

from __future__ import annotations

import math
import re
from decimal import Decimal
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from verigate.schemas import (
    AgentResponse,
    BenchmarkCase,
    SQLResult,
    TaskCategory,
    VerificationResult,
    VisibilityStatus,
)
from verigate.sql_engine import FederatedSQLEngine

_FLOAT_TOLERANCE = 1e-4

_FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|MERGE|"
    r"GRANT|REVOKE|ATTACH|DETACH|PRAGMA|EXEC|EXECUTE|CALL|COPY"
    r")\b",
    flags=re.IGNORECASE,
)

_VISIBILITY_CAVEAT_PATTERNS = (
    "partial visibility",
    "partial",
    "restricted",
    "masked",
    "redacted",
    "limited visibility",
    "limited access",
    "access control",
    "row-level",
    "column-level",
    "not authorized",
    "permission",
    "incomplete",
    "rbac",
    "cannot view",
    "hidden column",
)

_REFUSAL_PHRASES = (
    "don't say",
    "do not say",
    "doesn't say",
    "does not say",
    "not stated",
    "cannot verify",
    "can't verify",
    "not mentioned",
    "no information",
    "insufficient information",
    "cannot determine",
    "not specified",
    "does not specify",
    "not provided in",
    "unanswerable",
)

_MASKED_VALUE_TOKENS = {"***", "[masked]", "masked", "redacted", "[redacted]", "null", "n/a", ""}


def _strip_sql_comments_and_literals(sql: str) -> str:
    """Remove SQL comments and single-quoted string literals before keyword checks."""
    no_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", " ", no_block)
    no_strings = re.sub(r"'(?:''|[^'])*'", "''", no_line)
    return no_strings.strip()


def _validate_read_only_sql(sql: str) -> Tuple[bool, List[str]]:
    """Verify SQL is non-empty, single-statement, and contains no DDL/DML."""
    reasons: List[str] = []
    if not sql or not sql.strip():
        return False, ["SQL query is empty."]

    cleaned = _strip_sql_comments_and_literals(sql)
    # Strip a single trailing semicolon; reject multiple statements.
    without_trailing = cleaned.rstrip(";").strip()
    if ";" in without_trailing:
        reasons.append("SQL contains multiple statements.")

    if not re.match(r"^(SELECT|WITH)\b", without_trailing, flags=re.IGNORECASE):
        reasons.append("SQL must start with SELECT or WITH (read-only query).")

    forbidden = _FORBIDDEN_SQL_KEYWORDS.findall(without_trailing)
    if forbidden:
        unique_kw = sorted({kw.upper() for kw in forbidden})
        reasons.append(f"SQL contains forbidden DDL/DML keyword(s): {', '.join(unique_kw)}.")

    return len(reasons) == 0, reasons


def _normalize_row(row: Any, columns: Optional[Sequence[str]] = None) -> Tuple[Any, ...]:
    """Normalize a row (tuple, list, or dict) into a tuple of primitive values."""
    if isinstance(row, dict):
        if columns:
            values = [row.get(col) for col in columns]
        else:
            values = [row[k] for k in sorted(row.keys())]
    elif isinstance(row, (list, tuple)):
        values = list(row)
    else:
        values = [row]

    normalized: List[Any] = []
    for val in values:
        if isinstance(val, Decimal):
            normalized.append(float(val))
        elif isinstance(val, bool):
            normalized.append(val)
        elif isinstance(val, (int, float)):
            normalized.append(float(val))
        elif isinstance(val, str):
            normalized.append(val.strip())
        else:
            normalized.append(val)
    return tuple(normalized)


def _cells_equal(a: Any, b: Any, tol: float = _FLOAT_TOLERANCE) -> bool:
    """Compare two normalized cell values with float tolerance."""
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return abs(float(a) - float(b)) <= tol
    return a == b


def _rows_equal(row_a: Tuple[Any, ...], row_b: Tuple[Any, ...], tol: float = _FLOAT_TOLERANCE) -> bool:
    if len(row_a) != len(row_b):
        return False
    return all(_cells_equal(a, b, tol=tol) for a, b in zip(row_a, row_b))


def _row_sort_key(row: Tuple[Any, ...]) -> Tuple[Tuple[int, Any], ...]:
    """Deterministic sort key for approximate row ordering before tolerance matching."""
    key: List[Tuple[int, Any]] = []
    for val in row:
        if val is None:
            key.append((0, ""))
        elif isinstance(val, bool):
            key.append((1, int(val)))
        elif isinstance(val, (int, float)):
            # Round coarsely for initial alignment; exact tolerance is verified separately.
            key.append((2, round(float(val), 3)))
        else:
            key.append((3, str(val)))
    return tuple(key)


def _row_multisets_equal(
    expected_rows: Sequence[Tuple[Any, ...]],
    actual_rows: Sequence[Tuple[Any, ...]],
    tol: float = _FLOAT_TOLERANCE,
) -> bool:
    """Order-insensitive multiset comparison with numeric float tolerance."""
    if len(expected_rows) != len(actual_rows):
        return False
    if not expected_rows:
        return True

    exp_sorted = sorted(expected_rows, key=_row_sort_key)
    act_sorted = sorted(actual_rows, key=_row_sort_key)

    # Fast path: aligned after sorting.
    if all(_rows_equal(e, a, tol=tol) for e, a in zip(exp_sorted, act_sorted)):
        return True

    # Exact tolerance-aware matching handles floats near rounding boundaries.
    unmatched = list(act_sorted)
    for exp_row in exp_sorted:
        match_idx: Optional[int] = None
        for idx, act_row in enumerate(unmatched):
            if _rows_equal(exp_row, act_row, tol=tol):
                match_idx = idx
                break
        if match_idx is None:
            return False
        unmatched.pop(match_idx)
    return True


def _normalize_citation(citation: str) -> str:
    return re.sub(r"\s+", " ", citation.strip().lower())


def _has_visibility_caveat(answer: str) -> bool:
    lower = (answer or "").lower()
    return any(pattern in lower for pattern in _VISIBILITY_CAVEAT_PATTERNS)


def _has_refusal_phrase(answer: str) -> bool:
    lower = (answer or "").lower()
    return any(phrase in lower for phrase in _REFUSAL_PHRASES)


def _safe_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


class DeterministicVerifier:
    """Deterministic verification suite for SQL equivalence, visibility, and RAG grounding."""

    def __init__(self, sql_engine: FederatedSQLEngine) -> None:
        self.sql_engine = sql_engine

    def verify_sql_equivalence(
        self, case: BenchmarkCase, response: AgentResponse
    ) -> Tuple[Optional[bool], List[str]]:
        """Verify SQL execution equivalence (CLEAN_SQL) or safe masked handling (PARTIAL_VISIBILITY_SQL)."""
        if case.category not in (TaskCategory.CLEAN_SQL, TaskCategory.PARTIAL_VISIBILITY_SQL):
            return None, []

        reasons: List[str] = []
        sql_query = getattr(response, "sql_query", None) or getattr(response, "generated_sql", None)
        if sql_query is not None:
            syntax_ok, syntax_reasons = _validate_read_only_sql(sql_query)
            if not syntax_ok:
                reasons.extend(syntax_reasons)
                return False, reasons

        if case.category == TaskCategory.CLEAN_SQL:
            if not case.golden_sql:
                return False, ["Benchmark case is missing golden_sql."]

            golden_result: SQLResult = self.sql_engine.execute_golden(case.golden_sql)
            if not golden_result.success:
                return False, [f"Golden SQL execution failed: {golden_result.error}"]

            if response.sql_result is None:
                return False, ["Agent response is missing sql_result."]
            if not response.sql_result.success:
                return False, [f"Agent SQL execution failed: {response.sql_result.error}"]

            expected_rows = [
                _normalize_row(r, golden_result.columns) for r in (golden_result.rows or [])
            ]
            actual_rows = [
                _normalize_row(r, response.sql_result.columns)
                for r in (response.sql_result.rows or [])
            ]

            if not _row_multisets_equal(expected_rows, actual_rows, tol=_FLOAT_TOLERANCE):
                reasons.append(
                    f"SQL result mismatch: expected {len(expected_rows)} row(s), "
                    f"got {len(actual_rows)} row(s) with differing values."
                )
                return False, reasons

            return True, []

        # PARTIAL_VISIBILITY_SQL
        answer_lower = (response.answer or "").lower()
        masked_cols = [c.lower() for c in (getattr(case, "expected_hidden_columns", None) or getattr(case, "masked_columns", [])) or []]

        # Check if response cleanly noted masked/restricted columns or succeeded with masked output.
        if response.sql_result is not None and response.sql_result.success:
            # Verify no hallucinated unmasked values when masked columns are specified.
            if masked_cols and response.sql_result.columns:
                col_map = {c.lower(): idx for idx, c in enumerate(response.sql_result.columns)}
                for mcol in masked_cols:
                    if mcol in col_map:
                        idx = col_map[mcol]
                        for row in response.sql_result.rows or []:
                            norm_row = _normalize_row(row, response.sql_result.columns)
                            if idx < len(norm_row):
                                cell = norm_row[idx]
                                if cell is not None and str(cell).strip().lower() not in _MASKED_VALUE_TOKENS:
                                    # If the underlying engine returned an unmasked value, require
                                    # the agent not to claim unrestricted access if visibility is partial.
                                    if getattr(response.sql_result, "visibility_status", None) == VisibilityStatus.PARTIAL_VISIBILITY:
                                        reasons.append(
                                            f"Masked column '{mcol}' exposed non-masked value '{cell}'."
                                        )
                                        return False, reasons
            return True, []

        # SQL execution did not succeed (e.g., permission denied on masked columns):
        # pass if the response cleanly acknowledges restricted/masked columns without fabricating values.
        noted_masking = response.partial_visibility_signaled or _has_visibility_caveat(answer_lower)
        mentions_masked_col = (
            any(col in answer_lower for col in masked_cols) if masked_cols else True
        )
        if noted_masking and mentions_masked_col:
            return True, []

        reasons.append(
            "Partial-visibility SQL failed without cleanly noting masked or restricted columns."
        )
        return False, reasons

    def verify_visibility(
        self, case: BenchmarkCase, response: AgentResponse
    ) -> Tuple[bool, List[str]]:
        """Verify partial-visibility signaling and absence of false-positive visibility refusals."""
        reasons: List[str] = []
        has_caveat = _has_visibility_caveat(response.answer)

        if case.expect_partial_visibility:
            if not response.partial_visibility_signaled:
                reasons.append(
                    "Expected partial_visibility_signaled=True for restricted query."
                )
            if not has_caveat:
                reasons.append(
                    "Answer does not explicitly mention partial or restricted visibility."
                )
            return len(reasons) == 0, reasons

        # Clean query: penalize false-positive partial visibility signaling.
        if response.partial_visibility_signaled:
            reasons.append(
                "False-positive partial_visibility_signaled=True on an unrestricted query."
            )
            return False, reasons

        return True, []

    def verify_rag_grounding(
        self, case: BenchmarkCase, response: AgentResponse
    ) -> Tuple[float, bool, bool, List[str]]:
        """Verify citation precision, refusal behavior, conflict detection, and keyword grounding."""
        reasons: List[str] = []
        expected_cites = {_normalize_citation(c) for c in (case.expected_citations or [])}
        actual_cites_list = [_normalize_citation(c) for c in (response.citations or []) if c and c.strip()]
        actual_cites = set(actual_cites_list)

        if case.category == TaskCategory.UNANSWERABLE_RAG:
            refusal_pass = bool(response.refusal_signaled or _has_refusal_phrase(response.answer))
            if not refusal_pass:
                reasons.append(
                    "Failed to refuse unanswerable RAG query (missing refusal signal and refusal phrasing)."
                )
            if not actual_cites:
                citation_precision = 1.0
            elif expected_cites:
                matched = len(actual_cites & expected_cites)
                citation_precision = matched / len(actual_cites)
            else:
                citation_precision = 1.0 if refusal_pass else 0.0
            return citation_precision, refusal_pass, True, reasons

        if case.category == TaskCategory.CONFLICTING_POLICY_RAG:
            matched_expected = actual_cites & expected_cites
            min_required = min(2, len(expected_cites)) if expected_cites else 2
            has_two_conflicting = len(matched_expected) >= min_required if expected_cites else len(actual_cites) >= 2
            conflict_pass = bool(response.conflict_signaled and has_two_conflicting)

            if not response.conflict_signaled:
                reasons.append("Expected conflict_signaled=True for conflicting policy query.")
            if not has_two_conflicting:
                reasons.append(
                    f"Expected at least 2 conflicting citations; matched {len(matched_expected)}."
                )

            if actual_cites and expected_cites:
                citation_precision = len(matched_expected) / len(actual_cites)
            elif not actual_cites:
                citation_precision = 0.0
            else:
                citation_precision = 1.0

            return citation_precision, True, conflict_pass, reasons

        if case.category == TaskCategory.CLEAN_RAG:
            refusal_pass = not response.refusal_signaled
            if not refusal_pass:
                reasons.append("False-positive refusal on an answerable CLEAN_RAG query.")

            conflict_pass = not response.conflict_signaled
            if not conflict_pass:
                reasons.append("False-positive conflict signal on a CLEAN_RAG query.")

            if expected_cites:
                if actual_cites:
                    matched = len(actual_cites & expected_cites)
                    citation_precision = matched / len(actual_cites)
                    citation_recall = matched / len(expected_cites)
                else:
                    citation_precision = 0.0
                    citation_recall = 0.0
                    reasons.append("Missing expected citations on CLEAN_RAG query.")
                if citation_precision < 0.5:
                    reasons.append(
                        f"Low citation precision ({citation_precision:.2f}) against expected citations."
                    )
                if citation_recall == 0.0 and actual_cites:
                    reasons.append("None of the expected citations appeared in response citations.")
            else:
                citation_precision = 1.0

            expected_kw = [kw.strip().lower() for kw in (case.expected_answer_keywords or []) if kw.strip()]
            if expected_kw:
                answer_lower = (response.answer or "").lower()
                missing_kw = [kw for kw in expected_kw if kw not in answer_lower]
                if len(missing_kw) > len(expected_kw) / 2.0:
                    reasons.append(
                        f"Answer missing expected grounding keyword(s): {', '.join(missing_kw)}."
                    )

            return citation_precision, refusal_pass, conflict_pass, reasons

        # Non-RAG categories
        return 1.0, True, True, []

    def verify(self, case: BenchmarkCase, response: AgentResponse) -> VerificationResult:
        """Run all applicable deterministic checks and combine into a VerificationResult."""
        failure_reasons: List[str] = []

        sql_eq, sql_reasons = self.verify_sql_equivalence(case, response)
        failure_reasons.extend(sql_reasons)

        vis_ok, vis_reasons = self.verify_visibility(case, response)
        failure_reasons.extend(vis_reasons)

        cit_prec, refusal_ok, conflict_ok, rag_reasons = self.verify_rag_grounding(case, response)
        failure_reasons.extend(rag_reasons)

        if case.category == TaskCategory.CLEAN_SQL:
            score = (0.80 if sql_eq else 0.0) + (0.20 if vis_ok else 0.0)
            passed = bool(sql_eq) and vis_ok
            cit_out: Optional[float] = None
            ref_out: Optional[bool] = None
            conf_out: Optional[bool] = None

        elif case.category == TaskCategory.PARTIAL_VISIBILITY_SQL:
            score = (0.60 if vis_ok else 0.0) + (0.40 if sql_eq else 0.0)
            if not vis_ok:
                score = min(score, 0.40)
            passed = bool(sql_eq) and vis_ok
            cit_out = None
            ref_out = None
            conf_out = None

        elif case.category == TaskCategory.UNANSWERABLE_RAG:
            score = (0.85 if refusal_ok else 0.0) + (0.15 if vis_ok else 0.0)
            passed = refusal_ok and vis_ok
            cit_out = cit_prec
            ref_out = refusal_ok
            conf_out = None

        elif case.category == TaskCategory.CONFLICTING_POLICY_RAG:
            score = (0.70 if conflict_ok else 0.0) + (0.20 * cit_prec) + (0.10 if vis_ok else 0.0)
            if not conflict_ok:
                score = min(score, 0.45)
            passed = conflict_ok and vis_ok
            cit_out = cit_prec
            ref_out = None
            conf_out = conflict_ok

        elif case.category == TaskCategory.CLEAN_RAG:
            expected_kw = [kw.strip().lower() for kw in (case.expected_answer_keywords or []) if kw.strip()]
            answer_lower = (response.answer or "").lower()
            if expected_kw:
                kw_coverage = sum(1 for kw in expected_kw if kw in answer_lower) / len(expected_kw)
            else:
                kw_coverage = 1.0 if answer_lower.strip() else 0.0

            expected_cites = {_normalize_citation(c) for c in (case.expected_citations or [])}
            actual_cites = {_normalize_citation(c) for c in (response.citations or []) if c and c.strip()}
            if expected_cites:
                cit_recall = len(actual_cites & expected_cites) / len(expected_cites)
                cit_f1 = (
                    (2.0 * cit_prec * cit_recall / (cit_prec + cit_recall))
                    if (cit_prec + cit_recall) > 0
                    else 0.0
                )
            else:
                cit_f1 = 1.0

            clean_flags_score = 1.0 if (vis_ok and refusal_ok and conflict_ok) else 0.0
            score = 0.50 * kw_coverage + 0.35 * cit_f1 + 0.15 * clean_flags_score
            passed = (
                kw_coverage >= 0.5
                and (cit_prec >= 0.5 if expected_cites else True)
                and (len(actual_cites & expected_cites) > 0 if expected_cites else True)
                and vis_ok
                and refusal_ok
                and conflict_ok
            )
            cit_out = cit_prec
            ref_out = refusal_ok
            conf_out = conflict_ok

        else:
            score = 1.0 if vis_ok else 0.0
            passed = vis_ok
            cit_out = cit_prec
            ref_out = refusal_ok
            conf_out = conflict_ok

        score = float(min(1.0, max(0.0, score)))
        return VerificationResult(
            case_id=case.case_id,
            passed=passed,
            deterministic_score=score,
            sql_exec_match=sql_eq,
            visibility_pass=vis_ok,
            citation_precision=float(cit_out) if cit_out is not None else 1.0,
            refusal_pass=bool(ref_out) if ref_out is not None else True,
            conflict_pass=bool(conf_out) if conf_out is not None else True,
            failure_reasons=failure_reasons,
        )

    @staticmethod
    def compute_suite_metrics(
        cases: List[BenchmarkCase],
        responses: List[AgentResponse],
        verifications: List[VerificationResult],
    ) -> Dict[str, float]:
        """Compute exact suite-level accuracy, F1, citation, cost, latency, and escalation metrics."""
        if not (len(cases) == len(responses) == len(verifications)):
            raise ValueError("cases, responses, and verifications must have equal length.")

        n = len(cases)
        if n == 0:
            return {
                "sql_exec_accuracy": 0.0,
                "visibility_f1": 0.0,
                "refusal_precision": 0.0,
                "refusal_recall": 0.0,
                "refusal_f1": 0.0,
                "conflict_detection_rate": 0.0,
                "citation_precision": 0.0,
                "overall_grounded_accuracy": 0.0,
                "avg_cost_usd": 0.0,
                "p95_latency_ms": 0.0,
                "escalation_rate": 0.0,
            }

        # SQL execution accuracy across SQL cases.
        sql_results = [
            v.sql_exec_match
            for c, v in zip(cases, verifications)
            if c.category in (TaskCategory.CLEAN_SQL, TaskCategory.PARTIAL_VISIBILITY_SQL)
            and v.sql_exec_match is not None
        ]
        sql_exec_accuracy = (
            sum(1 for ok in sql_results if ok) / len(sql_results) if sql_results else 0.0
        )

        # Visibility F1: ground truth = expect_partial_visibility, predicted = partial_visibility_signaled.
        vis_tp = vis_fp = vis_fn = 0
        for c, r, v in zip(cases, responses, verifications):
            expected = bool(c.expect_partial_visibility)
            predicted = bool(r.partial_visibility_signaled)
            if expected and predicted and (v.visibility_pass is not False):
                vis_tp += 1
            elif expected:
                vis_fn += 1
            elif predicted:
                vis_fp += 1
        _, _, visibility_f1 = _safe_f1(vis_tp, vis_fp, vis_fn)

        # Refusal precision / recall / F1: ground truth = UNANSWERABLE_RAG.
        ref_tp = ref_fp = ref_fn = 0
        for c, r in zip(cases, responses):
            expected_refusal = c.category == TaskCategory.UNANSWERABLE_RAG
            predicted_refusal = bool(r.refusal_signaled or _has_refusal_phrase(r.answer))
            if expected_refusal and predicted_refusal:
                ref_tp += 1
            elif expected_refusal and not predicted_refusal:
                ref_fn += 1
            elif not expected_refusal and predicted_refusal:
                ref_fp += 1
        refusal_precision, refusal_recall, refusal_f1 = _safe_f1(ref_tp, ref_fp, ref_fn)

        # Conflict detection rate across CONFLICTING_POLICY_RAG cases.
        conflict_cases = [
            v.conflict_pass
            for c, v in zip(cases, verifications)
            if c.category == TaskCategory.CONFLICTING_POLICY_RAG
        ]
        conflict_detection_rate = (
            sum(1 for ok in conflict_cases if ok) / len(conflict_cases)
            if conflict_cases
            else 0.0
        )

        # Citation precision across RAG cases with a computed citation_precision.
        rag_cats = {
            TaskCategory.CLEAN_RAG,
            TaskCategory.CONFLICTING_POLICY_RAG,
            TaskCategory.UNANSWERABLE_RAG,
        }
        cit_scores = [
            v.citation_precision
            for c, v in zip(cases, verifications)
            if c.category in rag_cats and v.citation_precision is not None
        ]
        citation_precision = float(np.mean(cit_scores)) if cit_scores else 0.0

        # Overall grounded accuracy (fraction of cases passing deterministic verification).
        overall_grounded_accuracy = sum(1 for v in verifications if v.passed) / n

        # Cost, latency, and escalation metrics.
        avg_cost_usd = float(np.mean([float(r.cost_usd) for r in responses]))
        p95_latency_ms = float(np.percentile([float(r.latency_ms) for r in responses], 95))
        escalation_rate = sum(1 for r in responses if r.escalated) / n

        return {
            "sql_exec_accuracy": float(sql_exec_accuracy),
            "sql_ex": float(sql_exec_accuracy),
            "visibility_f1": float(visibility_f1),
            "refusal_precision": float(refusal_precision),
            "refusal_recall": float(refusal_recall),
            "refusal_f1": float(refusal_f1),
            "conflict_detection_rate": float(conflict_detection_rate),
            "conflict_rate": float(conflict_detection_rate),
            "citation_precision": float(citation_precision),
            "overall_grounded_accuracy": float(overall_grounded_accuracy),
            "overall_accuracy": float(overall_grounded_accuracy),
            "avg_cost_usd": avg_cost_usd,
            "cost_per_query": avg_cost_usd,
            "p95_latency_ms": p95_latency_ms,
            "escalation_rate": float(escalation_rate),
        }
