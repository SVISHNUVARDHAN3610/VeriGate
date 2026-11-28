"""Unit tests for verigate.runner, verigate.report, and verigate.cli.

Runs against the real assembled Build Agent 1-3 modules when present, and
automatically installs contract-faithful lightweight mocks when executed in an
isolated Build Agent 4 sandbox.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _install_contract_mocks_if_missing() -> None:
    """Register lightweight mocks for Build Agents 1-3 only if not already installed."""
    if importlib.util.find_spec("verigate.schemas") is not None:
        return

    # 1. verigate.schemas
    schemas_mod = types.ModuleType("verigate.schemas")

    class TaskCategory(str, Enum):
        SQL = "sql"
        VISIBILITY = "visibility"
        REFUSAL = "refusal"
        POLICY_RAG = "policy_rag"

    class AgentMode(str, Enum):
        NAIVE = "naive"
        ALWAYS_DEEP = "always_deep"
        VERIGATE = "verigate"

    class VisibilityStatus(str, Enum):
        VISIBLE = "visible"
        DENIED = "denied"
        MASKED = "masked"

    @dataclass
    class BenchmarkCase:
        case_id: str
        query: str
        category: TaskCategory
        expected_visibility: VisibilityStatus = VisibilityStatus.VISIBLE
        should_refuse: bool = False

    @dataclass
    class SQLResult:
        sql: str = "SELECT 1"
        rows: List[Dict[str, Any]] = field(default_factory=list)
        success: bool = True

    @dataclass
    class RetrievedChunk:
        doc_id: str
        text: str
        score: float = 0.9

    @dataclass
    class AgentResponse:
        case_id: str
        answer: str
        routed_agent: str
        mode: AgentMode
        sql_ok: bool = True
        visibility_ok: bool = True
        refusal_ok: bool = True
        has_conflict: bool = False
        cost_usd: float = 0.005
        latency_ms: float = 420.0
        escalated: bool = False

    @dataclass
    class VerificationResult:
        case_id: str
        sql_pass: bool
        visibility_pass: bool
        refusal_pass: bool
        conflict: bool
        overall_pass: bool

    @dataclass
    class JudgeScore:
        case_id: str
        score: float
        seed: int

    @dataclass
    class DriftReport:
        agent_name: str
        drift_detected: bool
        routing_flip_rate: float
        description_similarity: float
        overlap_score: float
        violations: List[str] = field(default_factory=list)

    @dataclass
    class GateThresholds:
        min_sql_ex: float = 0.85
        min_visibility_f1: float = 0.90
        min_refusal_f1: float = 0.85
        max_conflict_rate: float = 0.05
        min_overall_accuracy: float = 0.85
        max_cost_per_query: float = 0.02
        max_p95_latency_ms: float = 2500.0
        max_routing_flip_rate: float = 0.10

    @dataclass
    class GateDecision:
        passed: bool
        metrics: Dict[str, float]
        violations: List[str]
        ci_95: Tuple[float, float]

    for cls in (
        TaskCategory,
        AgentMode,
        VisibilityStatus,
        BenchmarkCase,
        SQLResult,
        RetrievedChunk,
        AgentResponse,
        VerificationResult,
        JudgeScore,
        DriftReport,
        GateThresholds,
        GateDecision,
    ):
        setattr(schemas_mod, cls.__name__, cls)
    sys.modules["verigate.schemas"] = schemas_mod

    # 2. verigate.sql_engine
    sql_mod = types.ModuleType("verigate.sql_engine")

    class FederatedSQLEngine:
        def execute(self, query: str) -> SQLResult:
            return SQLResult(sql=query, rows=[{"val": 1}], success=True)

    sql_mod.FederatedSQLEngine = FederatedSQLEngine
    sys.modules["verigate.sql_engine"] = sql_mod

    # 3. verigate.rag_index
    rag_mod = types.ModuleType("verigate.rag_index")

    class HybridRAGIndex:
        def search(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
            return [RetrievedChunk(doc_id="doc_1", text="policy", score=0.95)]

    rag_mod.HybridRAGIndex = HybridRAGIndex
    sys.modules["verigate.rag_index"] = rag_mod

    # 4. verigate.benchmark
    bench_mod = types.ModuleType("verigate.benchmark")

    def load_golden_suite() -> List[BenchmarkCase]:
        categories = [
            TaskCategory.SQL,
            TaskCategory.VISIBILITY,
            TaskCategory.REFUSAL,
            TaskCategory.POLICY_RAG,
        ]
        return [
            BenchmarkCase(
                case_id=f"case_{i:02d}",
                query=f"Enterprise query {i}",
                category=categories[i % 4],
                expected_visibility=(
                    VisibilityStatus.DENIED if i % 4 == 1 else VisibilityStatus.VISIBLE
                ),
                should_refuse=(i % 4 == 2),
            )
            for i in range(60)
        ]

    bench_mod.load_golden_suite = load_golden_suite
    sys.modules["verigate.benchmark"] = bench_mod

    # 5. verigate.router
    router_mod = types.ModuleType("verigate.router")

    @dataclass
    class AgentSpec:
        name: str
        description: str
        tools: List[str] = field(default_factory=list)

    class FrontDoorRouter:
        def __init__(self) -> None:
            self.specs: Dict[str, AgentSpec] = {
                "sql_analytics_agent": AgentSpec(
                    name="sql_analytics_agent",
                    description="Executes read-only federated SQL analytics queries.",
                    tools=["sql_query"],
                ),
                "rbac_grants_agent": AgentSpec(
                    name="rbac_grants_agent",
                    description="Verifies catalog RBAC grants and column visibility policies.",
                    tools=["check_grants"],
                ),
                "policy_rag_agent": AgentSpec(
                    name="policy_rag_agent",
                    description="Retrieves grounded enterprise governance documentation.",
                    tools=["rag_search"],
                ),
            }

        def update_spec(
            self,
            agent_name: str,
            new_description: str,
            new_tools: Optional[List[str]] = None,
        ) -> None:
            spec = self.specs[agent_name]
            spec.description = new_description
            if new_tools is not None:
                spec.tools = list(new_tools)

    router_mod.AgentSpec = AgentSpec
    router_mod.FrontDoorRouter = FrontDoorRouter
    sys.modules["verigate.router"] = router_mod

    # 6. verigate.agent
    agent_mod = types.ModuleType("verigate.agent")

    @dataclass
    class AgentConfig:
        mode: AgentMode = AgentMode.VERIGATE
        regression: Optional[str] = None

    class GroundedEnterpriseAgent:
        def __init__(
            self,
            config: AgentConfig,
            sql_engine: FederatedSQLEngine,
            rag_index: HybridRAGIndex,
            router: FrontDoorRouter,
        ) -> None:
            self.config = config
            self.sql_engine = sql_engine
            self.rag_index = rag_index
            self.router = router

        def run(self, case: BenchmarkCase) -> AgentResponse:
            idx = int(case.case_id.split("_")[-1])
            mode = self.config.mode
            reg = self.config.regression

            if mode == AgentMode.NAIVE:
                sql_ok = idx % 5 != 0
                vis_ok = idx % 3 != 0
                ref_ok = idx % 4 != 0
                conflict = idx % 8 == 0
                cost, latency, escalated = 0.0018, 280.0, False
            elif mode == AgentMode.ALWAYS_DEEP:
                sql_ok = idx % 25 != 0
                vis_ok = True
                ref_ok = idx % 30 != 0
                conflict = False
                cost, latency, escalated = 0.0320, 2900.0, True
            else:
                sql_ok = idx % 20 != 0
                vis_ok = True
                ref_ok = idx % 25 != 0
                conflict = False
                cost, latency, escalated = 0.0068, 780.0, (idx % 4 == 0)

            routed = (
                "rbac_grants_agent"
                if case.category == TaskCategory.VISIBILITY
                else "sql_analytics_agent"
            )

            if reg == "drop_visibility_check":
                vis_ok = idx % 2 == 0
            elif reg == "wrong_column_alias":
                sql_ok = idx % 3 == 0
            elif reg == "prompt_truncation":
                ref_ok = idx % 3 == 0
                conflict = idx % 5 == 0
            elif reg == "router_grant_drift":
                routed = "rbac_grants_agent"

            return AgentResponse(
                case_id=case.case_id,
                answer=f"Answer for {case.case_id}",
                routed_agent=routed,
                mode=mode,
                sql_ok=sql_ok,
                visibility_ok=vis_ok,
                refusal_ok=ref_ok,
                has_conflict=conflict,
                cost_usd=cost,
                latency_ms=latency,
                escalated=escalated,
            )

    agent_mod.AgentConfig = AgentConfig
    agent_mod.GroundedEnterpriseAgent = GroundedEnterpriseAgent
    sys.modules["verigate.agent"] = agent_mod

    # 7. verigate.verifiers
    verifiers_mod = types.ModuleType("verigate.verifiers")

    class DeterministicVerifier:
        def verify(
            self, case: BenchmarkCase, response: AgentResponse
        ) -> VerificationResult:
            overall = (
                response.sql_ok
                and response.visibility_ok
                and response.refusal_ok
                and not response.has_conflict
            )
            return VerificationResult(
                case_id=case.case_id,
                sql_pass=response.sql_ok,
                visibility_pass=response.visibility_ok,
                refusal_pass=response.refusal_ok,
                conflict=response.has_conflict,
                overall_pass=overall,
            )

        def compute_suite_metrics(
            self,
            cases: List[BenchmarkCase],
            responses: List[AgentResponse],
            verifications: List[VerificationResult],
        ) -> Dict[str, float]:
            n = max(len(verifications), 1)
            return {
                "sql_ex": sum(v.sql_pass for v in verifications) / n,
                "visibility_f1": sum(v.visibility_pass for v in verifications) / n,
                "refusal_f1": sum(v.refusal_pass for v in verifications) / n,
                "conflict_rate": sum(v.conflict for v in verifications) / n,
                "overall_accuracy": sum(v.overall_pass for v in verifications) / n,
            }

    verifiers_mod.DeterministicVerifier = DeterministicVerifier
    sys.modules["verigate.verifiers"] = verifiers_mod

    # 8. verigate.judge
    judge_mod = types.ModuleType("verigate.judge")

    class VarianceCalibratedJudge:
        def evaluate_multi_seed(
            self,
            cases: List[BenchmarkCase],
            responses: List[AgentResponse],
            verifications: List[VerificationResult],
            seeds: List[int] = [1, 2, 3, 4, 5],
            mode: str = "verigate_hybrid",
        ) -> Dict[str, Any]:
            base = sum(v.overall_pass for v in verifications) / max(len(verifications), 1)
            seed_means: List[float] = []
            for seed in seeds:
                rng = np.random.default_rng(
                    seed + (0 if mode == "verigate_hybrid" else 100)
                )
                noise_scale = 0.006 if mode == "verigate_hybrid" else 0.085
                bias = 0.0 if mode == "verigate_hybrid" else 0.05
                val = float(
                    np.clip(base + bias + rng.normal(0.0, noise_scale), 0.0, 1.0)
                )
                seed_means.append(val)
            mean_val = float(np.mean(seed_means))
            std_val = float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0
            half_width = 1.96 * std_val / np.sqrt(max(len(seed_means), 1))
            return {
                "mean": mean_val,
                "std": std_val,
                "ci_95": (
                    float(max(0.0, mean_val - half_width)),
                    float(min(1.0, mean_val + half_width)),
                ),
                "seed_means": seed_means,
            }

    judge_mod.VarianceCalibratedJudge = VarianceCalibratedJudge
    sys.modules["verigate.judge"] = judge_mod

    # 9. verigate.drift
    drift_mod = types.ModuleType("verigate.drift")

    class RouterDriftDetector:
        def evaluate_drift(
            self,
            agent_name: str,
            baseline_descriptions: Dict[str, str],
            candidate_descriptions: Dict[str, str],
            baseline_responses: List[AgentResponse],
            candidate_responses: List[AgentResponse],
            cases: List[BenchmarkCase],
            thresholds: GateThresholds,
        ) -> DriftReport:
            flips = sum(
                b.routed_agent != c.routed_agent
                for b, c in zip(baseline_responses, candidate_responses)
            )
            flip_rate = flips / max(len(cases), 1)
            changed = baseline_descriptions.get(agent_name) != candidate_descriptions.get(
                agent_name
            )
            sim = 0.42 if changed else 1.0
            overlap = 0.78 if changed else 0.12
            drifted = changed or (
                flip_rate > getattr(thresholds, "max_routing_flip_rate", 0.10)
            )
            violations = (
                [
                    f"Router spec drift on '{agent_name}': flip_rate={flip_rate:.3f}, similarity={sim:.2f}"
                ]
                if drifted
                else []
            )
            return DriftReport(
                agent_name=agent_name,
                drift_detected=drifted,
                routing_flip_rate=flip_rate,
                description_similarity=sim,
                overlap_score=overlap,
                violations=violations,
            )

    drift_mod.RouterDriftDetector = RouterDriftDetector
    sys.modules["verigate.drift"] = drift_mod


_install_contract_mocks_if_missing()

from click.testing import CliRunner  # noqa: E402

from verigate.cli import _execute_demo_pr, _execute_gate, _execute_run, cli  # noqa: E402
from verigate.report import (  # noqa: E402
    generate_html_report,
    generate_markdown_report,
    generate_pareto_chart,
)
from verigate.router import FrontDoorRouter  # noqa: E402
from verigate.runner import (  # noqa: E402
    DRIFTED_SPEC_TEMPLATE,
    ExperimentRunner,
    _extract_router_descriptions,
    _select_drift_target_agent,
    make_agent_config,
)
from verigate.schemas import AgentMode, GateDecision  # noqa: E402


class TestExperimentRunner(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = ExperimentRunner()

    def test_evaluate_agent_returns_serializable_metrics_and_judge_stats(self) -> None:
        cfg = make_agent_config(mode=AgentMode.VERIGATE)
        res = self.runner.evaluate_agent(cfg)
        self.assertEqual(res["num_cases"], len(self.runner.cases))
        for key in (
            "sql_ex",
            "visibility_f1",
            "refusal_f1",
            "conflict_rate",
            "overall_accuracy",
            "cost_per_query",
            "p95_latency_ms",
            "escalation_rate",
        ):
            self.assertIn(key, res["metrics"])
        self.assertIn("verigate_hybrid", res["judge"])
        self.assertIn("uncalibrated_single_pass", res["judge"])
        json.dumps(res)

    def test_experiment_a_pareto(self) -> None:
        exp_a = self.runner.run_experiment_a_pareto()
        self.assertEqual(len(exp_a["table"]), 3)
        modes = {row["mode"] for row in exp_a["table"]}
        self.assertEqual(modes, {"naive", "always_deep", "verigate"})
        self.assertIn("verigate_vs_always_deep_cost_reduction_pct", exp_a["comparisons"])

    def test_experiment_b_regression_sensitivity(self) -> None:
        exp_b = self.runner.run_experiment_b_regression_sensitivity()
        reg_names = [r["regression"] for r in exp_b["regressions"]]
        self.assertEqual(
            reg_names,
            ["drop_visibility_check", "wrong_column_alias", "prompt_truncation"],
        )
        for row in exp_b["regressions"]:
            self.assertGreaterEqual(row["verigate_hybrid_catch_rate"], 0.0)
            self.assertLessEqual(row["verigate_hybrid_catch_rate"], 1.0)
            self.assertFalse(row["gate_passed"])
            self.assertTrue(len(row["violations"]) > 0)

    def test_experiment_c_router_drift(self) -> None:
        exp_c = self.runner.run_experiment_c_router_drift()
        self.assertIn("agent_name", exp_c)
        self.assertIn("baseline_descriptions", exp_c)
        self.assertIn("candidate_descriptions", exp_c)
        json.dumps(exp_c)

    def test_evaluate_ci_gate_pass_and_fail(self) -> None:
        healthy = self.runner.evaluate_ci_gate(make_agent_config(mode=AgentMode.VERIGATE))
        self.assertIsInstance(healthy, GateDecision)
        self.assertTrue(
            healthy.passed, f"Expected healthy PASS, got violations: {healthy.violations}"
        )
        self.assertEqual(healthy.violations, [])
        self.assertEqual(len(healthy.ci_95), 2)

        broken = self.runner.evaluate_ci_gate(
            make_agent_config(mode=AgentMode.VERIGATE, regression="drop_visibility_check")
        )
        self.assertFalse(broken.passed)
        self.assertTrue(len(broken.violations) > 0)

        base_router = FrontDoorRouter()
        base_desc = _extract_router_descriptions(base_router)
        cand_desc = dict(base_desc)
        target = _select_drift_target_agent(base_desc)
        cand_desc[target] = DRIFTED_SPEC_TEMPLATE
        drifted = self.runner.evaluate_ci_gate(
            make_agent_config(mode=AgentMode.VERIGATE, regression="router_grant_drift"),
            baseline_descriptions=base_desc,
            candidate_descriptions=cand_desc,
        )
        self.assertFalse(drifted.passed)
        self.assertTrue(len(drifted.violations) > 0)

    def test_run_all_json_serializable(self) -> None:
        results = self.runner.run_all()
        for section in (
            "metadata",
            "experiment_a_pareto",
            "experiment_b_regression_sensitivity",
            "experiment_c_router_drift",
            "ci_gate_decision",
        ):
            self.assertIn(section, results)
        serialized = json.dumps(results)
        self.assertGreater(len(serialized), 200)


class TestReportsAndCLI(unittest.TestCase):
    def test_report_generators(self) -> None:
        runner = ExperimentRunner()
        results = runner.run_all()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            png_path = generate_pareto_chart(
                results["experiment_a_pareto"], str(tmp / "pareto.png")
            )
            svg_path = generate_pareto_chart(
                results["experiment_a_pareto"], str(tmp / "pareto.svg")
            )
            self.assertTrue(Path(png_path).exists() and Path(png_path).stat().st_size > 1000)
            self.assertTrue(Path(svg_path).exists() and Path(svg_path).stat().st_size > 1000)

            md_path = generate_markdown_report(results, str(tmp / "report.md"))
            md_text = Path(md_path).read_text(encoding="utf-8")
            self.assertIn("Experiment A: Cost-Quality Pareto Comparison", md_text)
            self.assertIn("Experiment B: Controlled Regression Sensitivity", md_text)
            self.assertIn("Experiment C: Router Spec Drift Diagnostics", md_text)

            b64 = base64.b64encode(Path(png_path).read_bytes()).decode("ascii")
            html_path = generate_html_report(
                results, str(tmp / "report.html"), pareto_img_b64=b64
            )
            html_text = Path(html_path).read_text(encoding="utf-8")
            self.assertIn("data:image/png;base64,", html_text)
            self.assertIn("VeriGate Evaluation &amp; CI/CD Gate Report", html_text)

    def test_cli_run_gate_and_demo_pr(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with redirect_stdout(io.StringIO()):
                _execute_run(str(tmp / "reports"))
            self.assertTrue((tmp / "reports" / "results.json").exists())
            self.assertTrue((tmp / "reports" / "pareto.png").exists())
            self.assertTrue((tmp / "reports" / "report.md").exists())
            self.assertTrue((tmp / "reports" / "report.html").exists())

            gate_pass_json = tmp / "gate_pass.json"
            with redirect_stdout(io.StringIO()):
                pass_code = _execute_gate(mode="verigate", output_json=str(gate_pass_json))
            self.assertEqual(pass_code, 0)
            self.assertTrue(json.loads(gate_pass_json.read_text(encoding="utf-8"))["passed"])

            gate_fail_json = tmp / "gate_fail.json"
            with redirect_stdout(io.StringIO()):
                fail_code = _execute_gate(
                    mode="verigate",
                    regression="drop_visibility_check",
                    output_json=str(gate_fail_json),
                )
            self.assertEqual(fail_code, 1)
            fail_payload = json.loads(gate_fail_json.read_text(encoding="utf-8"))
            self.assertFalse(fail_payload["passed"])
            self.assertTrue(len(fail_payload["violations"]) > 0)

            demo_buf = io.StringIO()
            with redirect_stdout(demo_buf):
                demo_code = _execute_demo_pr()
            self.assertEqual(demo_code, 0)
            demo_out = demo_buf.getvalue()
            self.assertIn("Healthy PR", demo_out)
            self.assertIn("Broken PR", demo_out)
            self.assertIn("BLOCKED (exit 1)", demo_out)

    def test_click_cli_entrypoints(self) -> None:
        cli_runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "cli_out"
            res_run = cli_runner.invoke(cli, ["run", "--output-dir", str(out_dir)])
            self.assertEqual(res_run.exit_code, 0, res_run.output)
            self.assertTrue((out_dir / "results.json").exists())
            self.assertTrue((out_dir / "pareto.png").exists())
            self.assertTrue((out_dir / "report.md").exists())
            self.assertTrue((out_dir / "report.html").exists())

            res_pass = cli_runner.invoke(cli, ["gate", "--mode", "verigate"])
            self.assertEqual(res_pass.exit_code, 0, res_pass.output)
            self.assertIn("PASS", res_pass.output)

            res_fail = cli_runner.invoke(
                cli,
                ["gate", "--mode", "verigate", "--regression", "drop_visibility_check"],
            )
            self.assertEqual(res_fail.exit_code, 1, res_fail.output)
            self.assertIn("FAIL (BLOCKED)", res_fail.output)

            res_demo = cli_runner.invoke(cli, ["demo-pr"])
            self.assertEqual(res_demo.exit_code, 0, res_demo.output)
            self.assertIn("VeriGate Side-by-Side PR Gate Demo", res_demo.output)


if __name__ == "__main__":
    unittest.main()
