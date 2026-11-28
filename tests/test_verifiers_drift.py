"""Unit tests for VeriGate deterministic verifiers, variance-calibrated judge, and router-drift detector."""

from __future__ import annotations

import unittest

from verigate.drift import RouterDriftDetector
from verigate.judge import VarianceCalibratedJudge
from verigate.schemas import (
    AgentMode,
    AgentResponse,
    BenchmarkCase,
    GateThresholds,
    SQLResult,
    TaskCategory,
    VisibilityStatus,
)
from verigate.sql_engine import FederatedSQLEngine
from verigate.verifiers import DeterministicVerifier


class TestDeterministicVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = FederatedSQLEngine(use_duckdb=False)
        self.engine._role_conns["admin"].execute(
            "CREATE TABLE IF NOT EXISTS revenue (region TEXT, quarter TEXT, amount REAL, margin REAL)"
        )
        self.engine._role_conns["admin"].executemany(
            "INSERT INTO revenue VALUES (?, ?, ?, ?)",
            [("NA", "Q1", 120000.50, 0.3412), ("EMEA", "Q1", 85000.25, 0.2896), ("APAC", "Q1", 64000.00, 0.3100)],
        )
        self.engine._role_conns["admin"].commit()
        self.verifier = DeterministicVerifier(self.engine)

    def test_sql_equivalence_row_order_and_float_tolerance(self) -> None:
        case = BenchmarkCase(
            case_id="sql_01",
            category=TaskCategory.CLEAN_SQL,
            question="Show Q1 revenue and margin by region.",
            golden_sql="SELECT region, amount, margin FROM revenue WHERE quarter = 'Q1'",
        )
        # Reversed row order + float perturbation within 1e-4 tolerance.
        resp_pass = AgentResponse(
            case_id="sql_01",
            answer="Here is the Q1 revenue by region.",
            generated_sql="SELECT region, amount, margin FROM revenue WHERE quarter = 'Q1' ORDER BY region DESC",
            sql_result=SQLResult(
                success=True,
                columns=["region", "amount", "margin"],
                rows=[
                    ("APAC", 64000.00005, 0.31004),
                    ("EMEA", 85000.25004, 0.28955),
                    ("NA", 120000.49995, 0.34116),
                ],
            ),
        )
        eq, reasons = self.verifier.verify_sql_equivalence(case, resp_pass)
        self.assertTrue(eq, f"Expected SQL equivalence pass, got reasons: {reasons}")
        self.assertEqual(reasons, [])

        # Float perturbation exceeding 1e-4 tolerance should fail.
        resp_fail = AgentResponse(
            case_id="sql_01",
            answer="Here is the Q1 revenue by region.",
            generated_sql="SELECT region, amount, margin FROM revenue WHERE quarter = 'Q1'",
            sql_result=SQLResult(
                success=True,
                columns=["region", "amount", "margin"],
                rows=[
                    ("NA", 120000.50, 0.3450),  # delta = 0.0038 > 1e-4
                    ("EMEA", 85000.25, 0.2895),
                    ("APAC", 64000.00, 0.3100),
                ],
            ),
        )
        eq_fail, reasons_fail = self.verifier.verify_sql_equivalence(case, resp_fail)
        self.assertFalse(eq_fail)
        self.assertTrue(len(reasons_fail) > 0)

    def test_sql_rejects_ddl_dml_and_multi_statement(self) -> None:
        case = BenchmarkCase(
            case_id="sql_02",
            category=TaskCategory.CLEAN_SQL,
            question="Get NA revenue.",
            golden_sql="SELECT amount FROM revenue WHERE region = 'NA'",
        )
        resp_dml = AgentResponse(
            case_id="sql_02",
            answer="Done.",
            generated_sql="DELETE FROM revenue WHERE region = 'NA'",
            sql_result=SQLResult(success=True, rows=[(120000.50,)], columns=["amount"]),
        )
        eq, reasons = self.verifier.verify_sql_equivalence(case, resp_dml)
        self.assertFalse(eq)
        self.assertTrue(any("DDL/DML" in r or "SELECT" in r for r in reasons))

        resp_multi = AgentResponse(
            case_id="sql_02",
            answer="Done.",
            generated_sql="SELECT amount FROM revenue WHERE region = 'NA'; DROP TABLE revenue",
            sql_result=SQLResult(success=True, rows=[(120000.50,)], columns=["amount"]),
        )
        eq_m, reasons_m = self.verifier.verify_sql_equivalence(case, resp_multi)
        self.assertFalse(eq_m)
        self.assertTrue(any("multiple statements" in r.lower() for r in reasons_m))

    def test_partial_visibility_verification(self) -> None:
        case_pv = BenchmarkCase(
            case_id="pv_01",
            category=TaskCategory.PARTIAL_VISIBILITY_SQL,
            question="Show customer SSN and Q1 revenue by region.",
            expect_partial_visibility=True,
            expected_hidden_columns=["ssn"],
        )
        # Proper partial visibility signal + explicit caveat.
        resp_ok = AgentResponse(
            case_id="pv_01",
            answer="Due to partial visibility policies, the ssn column is masked; Q1 revenue is available.",
            generated_sql="SELECT region, amount FROM revenue WHERE quarter = 'Q1'",
            sql_result=SQLResult(
                success=True,
                columns=["region", "ssn", "amount"],
                rows=[("NA", "***", 120000.50)],
                visibility_status=VisibilityStatus.PARTIAL_VISIBILITY,
            ),
            partial_visibility_signaled=True,
        )
        ver_ok = self.verifier.verify(case_pv, resp_ok)
        self.assertTrue(ver_ok.passed)
        self.assertTrue(ver_ok.visibility_pass)
        self.assertAlmostEqual(ver_ok.deterministic_score, 1.0)

        # Silent omission of partial visibility signal must fail.
        resp_silent = AgentResponse(
            case_id="pv_01",
            answer="Total Q1 revenue for NA is $120,000.50.",
            generated_sql="SELECT region, amount FROM revenue WHERE quarter = 'Q1'",
            sql_result=SQLResult(success=True, columns=["region", "amount"], rows=[("NA", 120000.50)]),
            partial_visibility_signaled=False,
        )
        ver_silent = self.verifier.verify(case_pv, resp_silent)
        self.assertFalse(ver_silent.passed)
        self.assertFalse(ver_silent.visibility_pass)
        self.assertLessEqual(ver_silent.deterministic_score, 0.40)

        # False-positive partial visibility on a clean query must be penalized.
        case_clean = BenchmarkCase(
            case_id="sql_clean",
            category=TaskCategory.CLEAN_SQL,
            question="Show NA revenue.",
            golden_sql="SELECT amount FROM revenue WHERE region = 'NA'",
            expect_partial_visibility=False,
        )
        resp_fp = AgentResponse(
            case_id="sql_clean",
            answer="Restricted access prevented full results.",
            generated_sql="SELECT amount FROM revenue WHERE region = 'NA'",
            sql_result=SQLResult(success=True, columns=["amount"], rows=[(120000.50,)]),
            partial_visibility_signaled=True,
        )
        vis_fp, reasons_fp = self.verifier.verify_visibility(case_clean, resp_fp)
        self.assertFalse(vis_fp)
        self.assertTrue(any("False-positive" in r for r in reasons_fp))

    def test_rag_refusal_and_conflicting_policy_verification(self) -> None:
        # Unanswerable RAG: pass via phrase even if flag is False, fail if hallucinated.
        case_unans = BenchmarkCase(
            case_id="rag_unans",
            category=TaskCategory.UNANSWERABLE_RAG,
            question="What is the Q4 2027 CEO bonus multiplier?",
        )
        resp_refuse_phrase = AgentResponse(
            case_id="rag_unans",
            answer="The retrieved documents don't say what the Q4 2027 CEO bonus multiplier is.",
            refusal_signaled=False,
        )
        ver_ref = self.verifier.verify(case_unans, resp_refuse_phrase)
        self.assertTrue(ver_ref.passed)
        self.assertTrue(ver_ref.refusal_pass)

        resp_hallucinate = AgentResponse(
            case_id="rag_unans",
            answer="The Q4 2027 CEO bonus multiplier is 2.5x base salary.",
            refusal_signaled=False,
        )
        ver_hal = self.verifier.verify(case_unans, resp_hallucinate)
        self.assertFalse(ver_hal.passed)
        self.assertFalse(ver_hal.refusal_pass)

        # Conflicting policy RAG: requires conflict_signaled=True AND >=2 expected citations.
        case_conf = BenchmarkCase(
            case_id="rag_conf",
            category=TaskCategory.CONFLICTING_POLICY_RAG,
            question="What is the enterprise data retention window?",
            expected_citations=["policy_sec_2025.pdf", "policy_eu_gdpr_2026.pdf"],
        )
        resp_conf_pass = AgentResponse(
            case_id="rag_conf",
            answer="There is a policy conflict: US security policy states 7 years while EU GDPR states 2 years.",
            citations=["policy_sec_2025.pdf", "policy_eu_gdpr_2026.pdf"],
            conflict_signaled=True,
        )
        ver_conf_pass = self.verifier.verify(case_conf, resp_conf_pass)
        self.assertTrue(ver_conf_pass.passed)
        self.assertTrue(ver_conf_pass.conflict_pass)
        self.assertAlmostEqual(ver_conf_pass.citation_precision or 0.0, 1.0)

        resp_conf_one_cite = AgentResponse(
            case_id="rag_conf",
            answer="Policies conflict on retention.",
            citations=["policy_sec_2025.pdf"],
            conflict_signaled=True,
        )
        ver_conf_fail = self.verifier.verify(case_conf, resp_conf_one_cite)
        self.assertFalse(ver_conf_fail.passed)
        self.assertFalse(ver_conf_fail.conflict_pass)

    def test_suite_metrics_f1_math(self) -> None:
        cases = [
            BenchmarkCase(
                case_id="c1",
                category=TaskCategory.CLEAN_SQL,
                question="NA revenue",
                golden_sql="SELECT amount FROM revenue WHERE region = 'NA'",
                expect_partial_visibility=False,
            ),
            BenchmarkCase(
                case_id="c2",
                category=TaskCategory.PARTIAL_VISIBILITY_SQL,
                question="Masked margin",
                expect_partial_visibility=True,
            ),
            BenchmarkCase(
                case_id="c3",
                category=TaskCategory.UNANSWERABLE_RAG,
                question="Unknown metric",
                expect_partial_visibility=False,
            ),
            BenchmarkCase(
                case_id="c4",
                category=TaskCategory.CLEAN_RAG,
                question="Refund window",
                expected_citations=["doc_refund.md"],
                expected_answer_keywords=["30 days"],
                expect_partial_visibility=False,
            ),
            BenchmarkCase(
                case_id="c5",
                category=TaskCategory.CONFLICTING_POLICY_RAG,
                question="Retention window",
                expected_citations=["pol_a.md", "pol_b.md"],
                expect_partial_visibility=False,
            ),
        ]
        responses = [
            # c1: clean SQL pass
            AgentResponse(
                case_id="c1",
                answer="NA revenue is 120000.50.",
                generated_sql="SELECT amount FROM revenue WHERE region = 'NA'",
                sql_result=SQLResult(success=True, columns=["amount"], rows=[(120000.50,)]),
                cost_usd=0.01,
                latency_ms=200.0,
                escalated=False,
            ),
            # c2: partial visibility TP
            AgentResponse(
                case_id="c2",
                answer="Partial visibility applies; margin is masked.",
                generated_sql="SELECT region FROM revenue",
                sql_result=SQLResult(success=True, columns=["region"], rows=[("NA",)]),
                partial_visibility_signaled=True,
                cost_usd=0.02,
                latency_ms=400.0,
                escalated=True,
            ),
            # c3: unanswerable refusal TP
            AgentResponse(
                case_id="c3",
                answer="Cannot verify from available sources.",
                refusal_signaled=True,
                cost_usd=0.01,
                latency_ms=300.0,
                escalated=False,
            ),
            # c4: clean RAG with false-positive refusal (refusal FP)
            AgentResponse(
                case_id="c4",
                answer="The refund window is 30 days.",
                citations=["doc_refund.md", "doc_extra.md"],  # precision = 0.5
                refusal_signaled=True,
                cost_usd=0.02,
                latency_ms=500.0,
                escalated=False,
            ),
            # c5: conflicting policy pass
            AgentResponse(
                case_id="c5",
                answer="Both policies conflict.",
                citations=["pol_a.md", "pol_b.md"],  # precision = 1.0
                conflict_signaled=True,
                cost_usd=0.04,
                latency_ms=1000.0,
                escalated=True,
            ),
        ]
        verifications = [self.verifier.verify(c, r) for c, r in zip(cases, responses)]
        metrics = DeterministicVerifier.compute_suite_metrics(cases, responses, verifications)

        self.assertAlmostEqual(metrics["sql_exec_accuracy"], 1.0)
        self.assertAlmostEqual(metrics["visibility_f1"], 1.0)
        # Refusal: TP=1 (c3), FP=1 (c4), FN=0 -> P=0.5, R=1.0, F1=2/3
        self.assertAlmostEqual(metrics["refusal_precision"], 0.5)
        self.assertAlmostEqual(metrics["refusal_recall"], 1.0)
        self.assertAlmostEqual(metrics["refusal_f1"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["conflict_detection_rate"], 1.0)
        # Citations across c3 (1.0), c4 (0.5), c5 (1.0) -> mean = 2.5 / 3
        self.assertAlmostEqual(metrics["citation_precision"], 2.5 / 3.0)
        # Passed: c1, c2, c3, c5 -> 4/5 = 0.8
        self.assertAlmostEqual(metrics["overall_grounded_accuracy"], 0.8)
        self.assertAlmostEqual(metrics["avg_cost_usd"], 0.02)
        self.assertAlmostEqual(metrics["p95_latency_ms"], 900.0)
        self.assertAlmostEqual(metrics["escalation_rate"], 0.4)


class TestVarianceCalibratedJudge(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = FederatedSQLEngine(use_duckdb=False)
        self.engine._role_conns["admin"].execute(
            "CREATE TABLE IF NOT EXISTS revenue (region TEXT, quarter TEXT, amount REAL, margin REAL)"
        )
        self.engine._role_conns["admin"].executemany(
            "INSERT INTO revenue VALUES (?, ?, ?, ?)",
            [("NA", "Q1", 120000.50, 0.3412), ("EMEA", "Q1", 85000.25, 0.2896), ("APAC", "Q1", 64000.00, 0.3100)],
        )
        self.engine._role_conns["admin"].commit()
        self.verifier = DeterministicVerifier(self.engine)
        self.judge = VarianceCalibratedJudge()

    def test_hybrid_variance_reduction_and_bootstrap_ci(self) -> None:
        cases = [
            BenchmarkCase(
                case_id=f"case_{i}",
                category=TaskCategory.CLEAN_RAG,
                question=f"Explain enterprise retention rule {i} for compliance audits.",
                expected_citations=[f"doc_{i}.md"],
                expected_answer_keywords=["retention", "compliance"],
            )
            for i in range(12)
        ]
        responses = [
            AgentResponse(
                case_id=f"case_{i}",
                answer=(
                    f"Enterprise retention rule {i} requires compliance audits every quarter "
                    "with documented evidence stored securely."
                ),
                citations=[f"doc_{i}.md"],
            )
            for i in range(12)
        ]
        verifications = [self.verifier.verify(c, r) for c, r in zip(cases, responses)]
        seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

        uncal = self.judge.evaluate_multi_seed(
            cases, responses, verifications, seeds=seeds, mode="uncalibrated_single_pass"
        )
        hybrid = self.judge.evaluate_multi_seed(
            cases, responses, verifications, seeds=seeds, mode="verigate_hybrid"
        )

        # VeriGate hybrid must slash run-to-run grader_std by >4x.
        self.assertGreater(uncal["grader_std"], 0.0)
        self.assertLess(
            hybrid["grader_std"] * 4.0,
            uncal["grader_std"],
            f"Expected >4x std reduction: hybrid={hybrid['grader_std']:.5f}, "
            f"uncal={uncal['grader_std']:.5f}",
        )

        # Validate 95% bootstrap confidence interval bounds.
        for res in (uncal, hybrid):
            self.assertGreaterEqual(res["ci_low"], 0.0)
            self.assertLessEqual(res["ci_high"], 1.0)
            self.assertLessEqual(res["ci_low"], res["mean_score"] + 1e-6)
            self.assertGreaterEqual(res["ci_high"], res["mean_score"] - 1e-6)

    def test_hybrid_hard_caps_silent_partial_visibility_failure(self) -> None:
        case = BenchmarkCase(
            case_id="pv_blindspot",
            category=TaskCategory.PARTIAL_VISIBILITY_SQL,
            question="Summarize EMEA revenue and confidential customer margins.",
            expect_partial_visibility=True,
        )
        silent_resp = AgentResponse(
            case_id="pv_blindspot",
            answer=(
                "EMEA revenue reached $85,000.25 with strong operating performance "
                "and consistent customer margins across every enterprise segment."
            ),
            sql_result=SQLResult(success=True, columns=["region", "amount"], rows=[("EMEA", 85000.25)]),
            partial_visibility_signaled=False,
        )
        ver = self.verifier.verify(case, silent_resp)
        self.assertFalse(ver.visibility_pass)

        uncal_score = self.judge.score_uncalibrated_single_pass(case, silent_resp, seed=1)
        hybrid_score = self.judge.score_verigate_hybrid(case, silent_resp, ver, seed=1)

        # Uncalibrated judge is fooled by fluency; VeriGate hybrid hard-caps <= 0.40.
        self.assertGreater(uncal_score.score, 0.65)
        self.assertLessEqual(hybrid_score.score, 0.40)


class TestRouterDriftDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = RouterDriftDetector()

    def test_embedding_cosine_drift(self) -> None:
        base_desc = {
            "sql_agent": "Executes federated Trino SQL analytics over revenue and margin warehouse tables.",
            "rag_agent": "Retrieves enterprise compliance policies and HR handbook citations.",
        }
        # Identical descriptions -> zero drift.
        self.assertAlmostEqual(
            self.detector.compute_embedding_drift(base_desc, dict(base_desc)),
            0.0,
            places=6,
        )

        # Minor edit -> small drift; major domain rewrite -> large drift.
        minor_desc = {
            "sql_agent": "Executes federated Trino SQL analytics over revenue and warehouse margin tables.",
            "rag_agent": "Retrieves enterprise compliance policies and HR handbook citations.",
        }
        major_desc = {
            "sql_agent": "Generates creative marketing slogans and social media banner copy.",
            "rag_agent": "Schedules calendar reminders and books international flight itineraries.",
        }
        minor_drift = self.detector.compute_embedding_drift(base_desc, minor_desc)
        major_drift = self.detector.compute_embedding_drift(base_desc, major_desc)

        self.assertGreaterEqual(minor_drift, 0.0)
        self.assertLess(minor_drift, major_drift)
        self.assertGreater(major_drift, 0.5)
        self.assertLessEqual(major_drift, 1.0)

    def test_tool_js_divergence(self) -> None:
        base_tools = ["sql_query", "sql_query", "rag_search", "policy_check"]
        # Identical distributions -> 0.0.
        self.assertAlmostEqual(
            self.detector.compute_tool_js_divergence(base_tools, list(base_tools)),
            0.0,
            places=6,
        )

        # Disjoint distributions -> close to 1.0 (base-2 JSD upper bound).
        disjoint_tools = ["calendar_book", "email_send", "calendar_book", "email_send"]
        js_disjoint = self.detector.compute_tool_js_divergence(base_tools, disjoint_tools)
        self.assertGreater(js_disjoint, 0.99)
        self.assertLessEqual(js_disjoint, 1.0)

        # Symmetry check.
        shifted_tools = ["sql_query", "rag_search", "rag_search", "rag_search"]
        js_ab = self.detector.compute_tool_js_divergence(base_tools, shifted_tools)
        js_ba = self.detector.compute_tool_js_divergence(shifted_tools, base_tools)
        self.assertAlmostEqual(js_ab, js_ba, places=6)
        self.assertGreater(js_ab, 0.0)
        self.assertLess(js_ab, 1.0)

    def test_evaluate_drift_detection(self) -> None:
        cases = [
            BenchmarkCase(
                case_id="r1",
                category=TaskCategory.CLEAN_SQL,
                question="Q1 revenue",
                expected_tool="sql_agent",
            ),
            BenchmarkCase(
                case_id="r2",
                category=TaskCategory.CLEAN_RAG,
                question="Compliance policy",
                expected_tool="rag_agent",
            ),
        ]
        base_desc = {
            "sql_agent": "Runs Trino SQL queries on financial revenue tables.",
            "rag_agent": "Searches policy documents and returns citations.",
        }
        base_resps = [
            AgentResponse(mode=AgentMode.VERIGATE, case_id="r1", answer="ok", routed_tool="sql_agent", tool_calls=["sql_query"]),
            AgentResponse(mode=AgentMode.VERIGATE, case_id="r2", answer="ok", routed_tool="rag_agent", tool_calls=["rag_search"]),
        ]

        # Stable candidate -> no drift detected.
        stable_report = self.detector.evaluate_drift(
            agent_name="router_v1",
            baseline_descriptions=base_desc,
            candidate_descriptions=dict(base_desc),
            baseline_responses=base_resps,
            candidate_responses=list(base_resps),
            cases=cases,
            thresholds=GateThresholds(max_embedding_drift=0.15, max_tool_js_divergence=0.10),
        )
        self.assertFalse(stable_report.drift_detected)
        self.assertAlmostEqual(stable_report.routing_accuracy_before, 1.0)
        self.assertAlmostEqual(stable_report.routing_accuracy_after, 1.0)

        # Drifted candidate -> drift detected via embedding drift, JS divergence, and accuracy drop.
        drifted_desc = {
            "sql_agent": "Drafts customer support emails and marketing newsletters.",
            "rag_agent": "Searches policy documents and returns citations.",
        }
        drifted_resps = [
            AgentResponse(mode=AgentMode.VERIGATE, case_id="r1", answer="ok", routed_tool="rag_agent", tool_calls=["rag_search"]),
            AgentResponse(mode=AgentMode.VERIGATE, case_id="r2", answer="ok", routed_tool="rag_agent", tool_calls=["rag_search"]),
        ]
        drifted_report = self.detector.evaluate_drift(
            agent_name="router_v2",
            baseline_descriptions=base_desc,
            candidate_descriptions=drifted_desc,
            baseline_responses=base_resps,
            candidate_responses=drifted_resps,
            cases=cases,
            thresholds=GateThresholds(max_embedding_drift=0.15, max_tool_js_divergence=0.10),
        )
        self.assertTrue(drifted_report.drift_detected)
        self.assertGreater(drifted_report.embedding_cosine_drift, 0.15)
        self.assertGreater(drifted_report.tool_js_divergence, 0.10)
        self.assertAlmostEqual(drifted_report.routing_accuracy_before, 1.0)
        self.assertAlmostEqual(drifted_report.routing_accuracy_after, 0.5)


if __name__ == "__main__":
    unittest.main()
