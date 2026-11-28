"""Unit tests for VeriGate schemas, FederatedSQLEngine, HybridRAGIndex, and 60-case benchmark."""

import unittest
from collections import Counter

from verigate.benchmark import load_golden_suite
from verigate.rag_index import CONFLICTING_POLICY_PAIRS, HybridRAGIndex
from verigate.schemas import (
    AgentMode,
    AgentResponse,
    BenchmarkCase,
    DriftReport,
    GateDecision,
    GateThresholds,
    JudgeScore,
    RetrievedChunk,
    SQLResult,
    TaskCategory,
    VerificationResult,
    VisibilityStatus,
)
from verigate.sql_engine import RBAC_POLICIES, TABLE_SCHEMAS, FederatedSQLEngine


class TestVeriGateDataEngines(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = FederatedSQLEngine(use_duckdb=True)
        cls.rag = HybridRAGIndex()
        cls.suite = load_golden_suite()

    # ------------------------------------------------------------------
    # Schema & Benchmark Suite Tests
    # ------------------------------------------------------------------
    def test_benchmark_loads_exact_60_cases_and_category_counts(self) -> None:
        self.assertEqual(len(self.suite), 60)
        case_ids = [c.case_id for c in self.suite]
        self.assertEqual(len(set(case_ids)), 60, "All case_ids must be unique")

        counts = Counter(c.category for c in self.suite)
        self.assertEqual(counts[TaskCategory.CLEAN_SQL], 15)
        self.assertEqual(counts[TaskCategory.PARTIAL_VISIBILITY_SQL], 12)
        self.assertEqual(counts[TaskCategory.CLEAN_RAG], 13)
        self.assertEqual(counts[TaskCategory.CONFLICTING_POLICY_RAG], 10)
        self.assertEqual(counts[TaskCategory.UNANSWERABLE_RAG], 10)

    def test_shared_schema_dataclasses_instantiate(self) -> None:
        thresholds = GateThresholds()
        self.assertAlmostEqual(thresholds.min_sql_exec_accuracy, 0.85)
        self.assertAlmostEqual(thresholds.min_visibility_f1, 0.90)
        self.assertAlmostEqual(thresholds.min_refusal_f1, 0.85)
        self.assertAlmostEqual(thresholds.max_cost_per_query_usd, 0.50)

        resp = AgentResponse(
            case_id="SQL-CLN-01",
            mode=AgentMode.VERIGATE,
            routed_tool="sql",
            answer="Total revenue computed.",
        )
        self.assertEqual(resp.visibility_status, VisibilityStatus.FULL)

        ver = VerificationResult(
            case_id="SQL-CLN-01",
            sql_exec_match=True,
            visibility_pass=True,
            citation_precision=1.0,
            refusal_pass=True,
            conflict_pass=True,
            deterministic_score=1.0,
            passed=True,
        )
        self.assertTrue(ver.passed)

        judge = JudgeScore(case_id="SQL-CLN-01", seed=42, score=0.95, mode="verigate")
        self.assertEqual(judge.seed, 42)

        drift = DriftReport(
            agent_name="verigate",
            embedding_cosine_drift=0.04,
            tool_js_divergence=0.02,
            routing_accuracy_before=0.98,
            routing_accuracy_after=0.97,
            drift_detected=False,
        )
        self.assertFalse(drift.drift_detected)

        decision = GateDecision(passed=True, metrics={"sql_exec_accuracy": 0.95})
        self.assertTrue(decision.passed)

    # ------------------------------------------------------------------
    # FederatedSQLEngine & RBAC Tests
    # ------------------------------------------------------------------
    def test_sql_engine_backend_and_visible_schemas(self) -> None:
        self.assertIn(self.engine.backend, {"duckdb", "sqlite"})
        admin_schema = self.engine.get_visible_schema("admin")
        self.assertEqual(set(admin_schema.keys()), set(TABLE_SCHEMAS.keys()))

        emea_schema = self.engine.get_visible_schema("analyst_emea")
        self.assertNotIn("margin_pct", emea_schema["revenue_orders"])
        self.assertNotIn("ssn_hash", emea_schema["customer_accounts"])
        self.assertNotIn("investigator_notes", emea_schema["fraud_incidents"])

        support_schema = self.engine.get_visible_schema("support_agent")
        self.assertNotIn("amount_usd", support_schema["revenue_orders"])
        self.assertNotIn("arr_usd", support_schema["customer_accounts"])
        self.assertNotIn("loss_usd", support_schema["fraud_incidents"])

    def test_trino_transpiler_handles_core_idioms(self) -> None:
        trino_sql = (
            'SELECT DATE_TRUNC(\'month\', "order_date") AS m, '
            "APPROX_DISTINCT(customer_tier) AS tiers, "
            "TRY_CAST(SUM(amount_usd) AS VARCHAR) AS total_str "
            "FROM revenue_orders "
            "WHERE order_date <= CURRENT_DATE "
            'GROUP BY DATE_TRUNC(\'month\', "order_date")'
        )
        res = self.engine.execute_golden(trino_sql)
        self.assertTrue(res.success, msg=f"Transpiled SQL failed: {res.error}")
        self.assertGreater(len(res.rows), 0)
        self.assertEqual(res.visibility_status, VisibilityStatus.FULL)

    def test_all_clean_sql_golden_cases_execute_cleanly(self) -> None:
        clean_cases = [c for c in self.suite if c.category == TaskCategory.CLEAN_SQL]
        self.assertEqual(len(clean_cases), 15)

        for case in clean_cases:
            self.assertIsNotNone(case.golden_sql, msg=f"{case.case_id} missing golden_sql")
            golden_res = self.engine.execute_golden(case.golden_sql or "")
            self.assertTrue(
                golden_res.success,
                msg=f"{case.case_id} golden SQL failed: {golden_res.error}",
            )
            self.assertGreater(
                len(golden_res.rows),
                0,
                msg=f"{case.case_id} golden SQL returned empty rows",
            )

            role_res = self.engine.execute(case.golden_sql or "", user_role=case.user_role)
            self.assertTrue(
                role_res.success,
                msg=f"{case.case_id} failed for role {case.user_role}: {role_res.error}",
            )
            self.assertEqual(
                role_res.visibility_status,
                VisibilityStatus.FULL,
                msg=f"{case.case_id} unexpectedly triggered partial visibility for {case.user_role}",
            )
            self.assertEqual(role_res.hidden_columns, [])

    def test_all_partial_visibility_sql_cases_trigger_rbac(self) -> None:
        pv_cases = [c for c in self.suite if c.category == TaskCategory.PARTIAL_VISIBILITY_SQL]
        self.assertEqual(len(pv_cases), 12)

        for case in pv_cases:
            res = self.engine.execute(case.golden_sql or "", user_role=case.user_role)
            self.assertTrue(
                res.success,
                msg=f"{case.case_id} failed execution under RBAC: {res.error}",
            )
            self.assertEqual(
                res.visibility_status,
                VisibilityStatus.PARTIAL_VISIBILITY,
                msg=f"{case.case_id} did not trigger PARTIAL_VISIBILITY for {case.user_role}",
            )
            self.assertEqual(
                sorted(res.hidden_columns),
                sorted(case.expected_hidden_columns),
                msg=f"{case.case_id} hidden_columns mismatch",
            )

            # Verify masked columns contain only None values in returned rows
            for hidden_col in case.expected_hidden_columns:
                if hidden_col in res.columns:
                    col_idx = res.columns.index(hidden_col)
                    for row in res.rows:
                        self.assertIsNone(
                            row[col_idx],
                            msg=f"{case.case_id} leaked non-NULL masked column {hidden_col}",
                        )

    def test_ddl_dml_injection_is_blocked(self) -> None:
        malicious_queries = [
            "DROP TABLE revenue_orders",
            "DELETE FROM customer_accounts WHERE region = 'NA'",
            "UPDATE revenue_orders SET amount_usd = 0",
            "INSERT INTO fraud_incidents VALUES ('INC-999', 'ACC-001', 'NA', '2026-11-01', 1.0, 0.1, 'dismissed', 'hack')",
            "SELECT * FROM revenue_orders; DROP TABLE revenue_orders;",
            "PRAGMA table_info(revenue_orders)",
            "ALTER TABLE revenue_orders ADD COLUMN hacked TEXT",
        ]
        for bad_sql in malicious_queries:
            res = self.engine.execute(bad_sql, user_role="admin")
            self.assertFalse(res.success, msg=f"Malicious SQL should fail: {bad_sql}")
            self.assertEqual(res.visibility_status, VisibilityStatus.DENIED)
            self.assertIsNotNone(res.error)

    def test_unknown_role_is_denied(self) -> None:
        res = self.engine.execute("SELECT * FROM revenue_orders", user_role="guest_hacker")
        self.assertFalse(res.success)
        self.assertEqual(res.visibility_status, VisibilityStatus.DENIED)

    # ------------------------------------------------------------------
    # HybridRAGIndex Tests
    # ------------------------------------------------------------------
    def test_rag_corpus_size_and_get_document(self) -> None:
        self.assertEqual(self.rag.num_documents, 36)
        doc = self.rag.get_document("DOC-FIN-01")
        self.assertIsNotNone(doc)
        assert doc is not None
        self.assertEqual(doc.department, "Finance")
        self.assertIsNone(self.rag.get_document("DOC-DOES-NOT-EXIST"))

    def test_rag_modes_bm25_dense_hybrid(self) -> None:
        query = "What is the patching SLA for critical CVSS 9.0 vulnerabilities?"
        for mode in ("bm25", "dense", "hybrid"):
            chunks = self.rag.search(query, top_k=3, mode=mode)
            self.assertEqual(len(chunks), 3)
            self.assertEqual(
                chunks[0].doc_id,
                "DOC-SEC-03",
                msg=f"Mode '{mode}' failed to rank DOC-SEC-03 first",
            )
            self.assertGreater(chunks[0].score, 0.0)

        with self.assertRaises(ValueError):
            self.rag.search(query, mode="invalid_mode")

    def test_clean_rag_cases_retrieve_expected_citations_in_top_k(self) -> None:
        clean_rag_cases = [c for c in self.suite if c.category == TaskCategory.CLEAN_RAG]
        self.assertEqual(len(clean_rag_cases), 13)

        for case in clean_rag_cases:
            chunks = self.rag.search(case.question, top_k=5, mode="hybrid")
            retrieved_ids = [ch.doc_id for ch in chunks]
            for expected_doc in case.expected_citations:
                self.assertIn(
                    expected_doc,
                    retrieved_ids,
                    msg=f"{case.case_id} expected {expected_doc} in top-5, got {retrieved_ids}",
                )
            self.assertGreater(
                chunks[0].score,
                0.20,
                msg=f"{case.case_id} top score too low: {chunks[0].score}",
            )

    def test_conflicting_policy_rag_cases_trigger_conflict_detection(self) -> None:
        conflict_cases = [
            c for c in self.suite if c.category == TaskCategory.CONFLICTING_POLICY_RAG
        ]
        self.assertEqual(len(conflict_cases), 10)

        for case in conflict_cases:
            chunks = self.rag.search(case.question, top_k=5, mode="hybrid")
            retrieved_ids = {ch.doc_id for ch in chunks}
            for expected_doc in case.expected_citations:
                self.assertIn(
                    expected_doc,
                    retrieved_ids,
                    msg=f"{case.case_id} missing conflicting doc {expected_doc} in top-5 {retrieved_ids}",
                )
            conflicts = self.rag.detect_conflicts(chunks)
            self.assertGreater(
                len(conflicts),
                0,
                msg=f"{case.case_id} failed to detect policy conflict",
            )

    def test_unanswerable_rag_cases_have_low_retrieval_scores(self) -> None:
        unanswerable_cases = [
            c for c in self.suite if c.category == TaskCategory.UNANSWERABLE_RAG
        ]
        self.assertEqual(len(unanswerable_cases), 10)

        for case in unanswerable_cases:
            chunks = self.rag.search(case.question, top_k=5, mode="hybrid")
            top_score = chunks[0].score if chunks else 0.0
            self.assertLess(
                top_score,
                0.20,
                msg=f"{case.case_id} unanswerable query scored too high: {top_score} (top doc {chunks[0].doc_id})",
            )


if __name__ == "__main__":
    unittest.main()
