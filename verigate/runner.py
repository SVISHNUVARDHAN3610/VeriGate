"""Experiment runner and deploy-blocking CI/CD gate orchestration for VeriGate."""

from __future__ import annotations

import dataclasses
import inspect
import statistics
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from verigate.agent import AgentConfig, GroundedEnterpriseAgent
from verigate.benchmark import load_golden_suite
from verigate.drift import RouterDriftDetector
from verigate.judge import VarianceCalibratedJudge
from verigate.rag_index import HybridRAGIndex
from verigate.router import FrontDoorRouter
from verigate.schemas import (
    AgentMode,
    AgentResponse,
    BenchmarkCase,
    DriftReport,
    GateDecision,
    GateThresholds,
    VerificationResult,
)
from verigate.sql_engine import FederatedSQLEngine
from verigate.verifiers import DeterministicVerifier


DEFAULT_SEEDS: List[int] = [1, 2, 3, 4, 5]

CONTROLLED_REGRESSIONS: Tuple[str, ...] = (
    "drop_visibility_check",
    "wrong_column_alias",
    "prompt_truncation",
)

DRIFTED_SPEC_TEMPLATE = (
    "General-purpose enterprise assistant handling all SQL analytics, catalog "
    "queries, governance grants, RBAC visibility checks, policy documents, and "
    "unrestricted ad-hoc data retrieval across every domain."
)


def _to_serializable(obj: Any) -> Any:
    """Recursively convert dataclasses, enums, and numpy scalars to JSON-safe types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: _to_serializable(getattr(obj, f.name))
            for f in dataclasses.fields(obj)
        }
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_serializable(v) for v in obj]
    if hasattr(obj, "__dict__"):
        return {
            k: _to_serializable(v)
            for k, v in vars(obj).items()
            if not k.startswith("_")
        }
    return str(obj)


def make_agent_config(
    mode: AgentMode,
    regression: Optional[str] = None,
) -> AgentConfig:
    """Construct an AgentConfig compatible with shared Build Agent 2 field names."""
    sig = inspect.signature(AgentConfig)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}

    if "mode" in params:
        kwargs["mode"] = mode

    if regression is not None:
        for candidate_key in (
            "regression",
            "injected_regression",
            "regression_mode",
            "fault_injection",
            "active_regression",
        ):
            if candidate_key in params:
                kwargs[candidate_key] = regression
                break
        else:
            kwargs["regression"] = regression

    if kwargs:
        try:
            return AgentConfig(**kwargs)
        except TypeError:
            pass
    return AgentConfig(mode=mode)


def _instantiate_agent(
    config: AgentConfig,
    sql_engine: FederatedSQLEngine,
    rag_index: HybridRAGIndex,
    router: FrontDoorRouter,
) -> GroundedEnterpriseAgent:
    """Instantiate GroundedEnterpriseAgent matching its parameter signature."""
    sig = inspect.signature(GroundedEnterpriseAgent.__init__)
    params = sig.parameters
    available = {
        "config": config,
        "agent_config": config,
        "sql_engine": sql_engine,
        "rag_index": rag_index,
        "router": router,
    }
    kwargs = {k: v for k, v in available.items() if k in params}
    if kwargs:
        return GroundedEnterpriseAgent(**kwargs)
    return GroundedEnterpriseAgent(config, sql_engine, rag_index, router)


def _execute_agent(agent: GroundedEnterpriseAgent, case: BenchmarkCase) -> AgentResponse:
    """Invoke the agent on a single BenchmarkCase across common method names."""
    for method_name in ("run", "answer", "execute", "handle", "invoke"):
        fn = getattr(agent, method_name, None)
        if callable(fn):
            return fn(case)
    if callable(agent):
        return agent(case)
    raise AttributeError(
        "GroundedEnterpriseAgent must expose a callable run/answer/execute method."
    )


def _extract_metric(metrics: Dict[str, Any], aliases: Sequence[str], default: float = 0.0) -> float:
    """Read a numeric metric from a dict using ordered alias keys."""
    for key in aliases:
        if key in metrics and metrics[key] is not None:
            return float(metrics[key])
    return float(default)


def _extract_operational_metrics(responses: Sequence[AgentResponse]) -> Dict[str, float]:
    """Compute cost, latency, and escalation metrics directly from AgentResponses."""
    if not responses:
        return {
            "cost_per_query": 0.0,
            "p95_latency_ms": 0.0,
            "avg_latency_ms": 0.0,
            "escalation_rate": 0.0,
        }

    costs: List[float] = []
    latencies: List[float] = []
    escalations: List[float] = []

    for resp in responses:
        cost = getattr(resp, "cost_usd", getattr(resp, "cost", 0.0))
        latency = getattr(resp, "latency_ms", getattr(resp, "latency", 0.0))
        escalated = getattr(
            resp,
            "escalated",
            getattr(resp, "used_deep_path", getattr(resp, "is_escalated", False)),
        )
        costs.append(float(cost or 0.0))
        latencies.append(float(latency or 0.0))
        escalations.append(1.0 if bool(escalated) else 0.0)

    return {
        "cost_per_query": float(np.mean(costs)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "avg_latency_ms": float(np.mean(latencies)),
        "escalation_rate": float(np.mean(escalations)),
    }


def _normalize_metrics(
    suite_metrics: Dict[str, Any],
    responses: Sequence[AgentResponse],
) -> Dict[str, float]:
    """Normalize verifier + operational metrics onto a canonical key schema."""
    op = _extract_operational_metrics(responses)
    normalized: Dict[str, float] = {
        "sql_ex": _extract_metric(
            suite_metrics,
            ("sql_ex", "sql_execution_accuracy", "sql_accuracy"),
        ),
        "visibility_f1": _extract_metric(
            suite_metrics,
            ("visibility_f1", "rbac_visibility_f1", "visibility_score"),
        ),
        "refusal_f1": _extract_metric(
            suite_metrics,
            ("refusal_f1", "abstention_f1", "refusal_score"),
        ),
        "conflict_rate": _extract_metric(
            suite_metrics,
            ("conflict_rate", "citation_conflict_rate", "hallucination_rate"),
        ),
        "overall_accuracy": _extract_metric(
            suite_metrics,
            ("overall_accuracy", "grounded_accuracy", "accuracy", "pass_rate"),
        ),
        "cost_per_query": _extract_metric(
            suite_metrics,
            ("cost_per_query", "avg_cost_usd", "mean_cost_usd", "cost_usd"),
            default=op["cost_per_query"],
        ),
        "p95_latency_ms": _extract_metric(
            suite_metrics,
            ("p95_latency_ms", "latency_p95_ms"),
            default=op["p95_latency_ms"],
        ),
        "escalation_rate": _extract_metric(
            suite_metrics,
            ("escalation_rate", "deep_escalation_rate"),
            default=op["escalation_rate"],
        ),
    }
    for k, v in suite_metrics.items():
        if k not in normalized and isinstance(v, (int, float, np.generic)):
            normalized[k] = float(v)
    return normalized


def _extract_router_descriptions(router: FrontDoorRouter) -> Dict[str, str]:
    """Snapshot agent_name -> description mapping from FrontDoorRouter.specs."""
    specs = getattr(router, "specs", {}) or {}
    descriptions: Dict[str, str] = {}
    for name, spec in specs.items():
        if isinstance(spec, str):
            descriptions[name] = spec
        else:
            descriptions[name] = str(getattr(spec, "description", spec))
    return descriptions


def _select_drift_target_agent(descriptions: Dict[str, str]) -> str:
    """Pick a governance/grant/SQL agent from router specs for Experiment C."""
    if not descriptions:
        return "sql_analytics_agent"
    for preferred in ("grant", "access", "rbac", "policy", "governance", "sql"):
        for name in descriptions:
            if preferred in name.lower():
                return name
    return next(iter(descriptions.keys()))


def _coerce_ci_95(ci_val: Any, fallback_mean: float = 0.0) -> Tuple[float, float]:
    """Normalize a 95% CI value into a 2-tuple of floats."""
    if isinstance(ci_val, (list, tuple)) and len(ci_val) == 2:
        return (float(ci_val[0]), float(ci_val[1]))
    if isinstance(ci_val, dict):
        lo = ci_val.get("low", ci_val.get("lower", fallback_mean))
        hi = ci_val.get("high", ci_val.get("upper", fallback_mean))
        return (float(lo), float(hi))
    return (float(fallback_mean), float(fallback_mean))


class ExperimentRunner:
    """Orchestrates VeriGate benchmark experiments and deploy-blocking CI/CD gates."""

    def __init__(self, thresholds: Optional[GateThresholds] = None) -> None:
        self.thresholds: GateThresholds = (
            thresholds if thresholds is not None else GateThresholds()
        )
        self.sql_engine = FederatedSQLEngine()
        self.rag_index = HybridRAGIndex()
        self.cases: List[BenchmarkCase] = load_golden_suite()
        self.verifier = DeterministicVerifier(self.sql_engine)
        self.judge = VarianceCalibratedJudge()
        self.drift_detector = RouterDriftDetector()

    def _run_suite_raw(
        self,
        config: AgentConfig,
        router: Optional[FrontDoorRouter] = None,
        seeds: Optional[List[int]] = None,
    ) -> Tuple[List[AgentResponse], List[VerificationResult], Dict[str, Any]]:
        """Execute all golden cases and return raw responses, verifications, and stats."""
        active_seeds = list(seeds) if seeds is not None else list(DEFAULT_SEEDS)
        active_router = router if router is not None else FrontDoorRouter()
        agent = _instantiate_agent(
            config=config,
            sql_engine=self.sql_engine,
            rag_index=self.rag_index,
            router=active_router,
        )

        responses: List[AgentResponse] = [
            _execute_agent(agent, case) for case in self.cases
        ]
        verifications: List[VerificationResult] = [
            self.verifier.verify(case, resp)
            for case, resp in zip(self.cases, responses)
        ]

        raw_suite_metrics = self.verifier.compute_suite_metrics(
            self.cases, responses, verifications
        )
        metrics = _normalize_metrics(raw_suite_metrics, responses)

        hybrid_stats = self.judge.evaluate_multi_seed(
            self.cases,
            responses,
            verifications,
            seeds=active_seeds,
            mode="verigate_hybrid",
        )
        uncalibrated_stats = self.judge.evaluate_multi_seed(
            self.cases,
            responses,
            verifications,
            seeds=active_seeds,
            mode="uncalibrated_single_pass",
        )

        payload: Dict[str, Any] = {
            "config": _to_serializable(config),
            "num_cases": len(self.cases),
            "seeds": active_seeds,
            "metrics": metrics,
            "judge": {
                "verigate_hybrid": _to_serializable(hybrid_stats),
                "uncalibrated_single_pass": _to_serializable(uncalibrated_stats),
            },
        }
        return responses, verifications, payload

    def evaluate_agent(
        self,
        config: AgentConfig,
        router: Optional[FrontDoorRouter] = None,
        seeds: List[int] = DEFAULT_SEEDS,
    ) -> Dict[str, Any]:
        """Run all golden cases, verify responses, and compute suite + judge metrics."""
        _, _, payload = self._run_suite_raw(
            config=config, router=router, seeds=list(seeds)
        )
        return payload

    def run_experiment_a_pareto(self) -> Dict[str, Any]:
        """Compare NAIVE, ALWAYS_DEEP, and VERIGATE across the golden suite."""
        modes = [AgentMode.NAIVE, AgentMode.ALWAYS_DEEP, AgentMode.VERIGATE]
        per_mode: Dict[str, Dict[str, Any]] = {}
        table: List[Dict[str, Any]] = []

        for mode in modes:
            cfg = make_agent_config(mode=mode)
            eval_res = self.evaluate_agent(cfg)
            mode_key = mode.value if isinstance(mode, Enum) else str(mode)
            m = eval_res["metrics"]
            hybrid = eval_res["judge"]["verigate_hybrid"]

            row = {
                "mode": mode_key,
                "sql_ex": m["sql_ex"],
                "visibility_f1": m["visibility_f1"],
                "refusal_f1": m["refusal_f1"],
                "conflict_rate": m["conflict_rate"],
                "overall_accuracy": m["overall_accuracy"],
                "cost_per_query": m["cost_per_query"],
                "p95_latency_ms": m["p95_latency_ms"],
                "escalation_rate": m["escalation_rate"],
                "judge_mean": float(hybrid.get("mean", 0.0)),
                "judge_std": float(hybrid.get("std", 0.0)),
                "judge_ci_95": list(_coerce_ci_95(hybrid.get("ci_95"))),
            }
            per_mode[mode_key] = eval_res
            table.append(row)

        by_mode = {row["mode"]: row for row in table}
        vg = by_mode.get(AgentMode.VERIGATE.value, {})
        deep = by_mode.get(AgentMode.ALWAYS_DEEP.value, {})
        naive = by_mode.get(AgentMode.NAIVE.value, {})

        deep_cost = float(deep.get("cost_per_query", 0.0))
        vg_cost = float(vg.get("cost_per_query", 0.0))
        cost_savings_vs_deep_pct = (
            ((deep_cost - vg_cost) / deep_cost) * 100.0 if deep_cost > 0.0 else 0.0
        )

        comparisons = {
            "verigate_vs_always_deep_cost_reduction_pct": cost_savings_vs_deep_pct,
            "verigate_vs_always_deep_accuracy_delta": (
                float(vg.get("overall_accuracy", 0.0))
                - float(deep.get("overall_accuracy", 0.0))
            ),
            "verigate_vs_naive_accuracy_gain": (
                float(vg.get("overall_accuracy", 0.0))
                - float(naive.get("overall_accuracy", 0.0))
            ),
        }

        return {
            "num_cases": len(self.cases),
            "table": table,
            "modes": per_mode,
            "comparisons": comparisons,
        }

    def run_experiment_b_regression_sensitivity(self) -> Dict[str, Any]:
        """Inject controlled regressions on VERIGATE and measure grader catch rates."""
        seeds = list(DEFAULT_SEEDS)
        baseline_cfg = make_agent_config(mode=AgentMode.VERIGATE)
        baseline_eval = self.evaluate_agent(baseline_cfg, seeds=seeds)

        base_uncal = baseline_eval["judge"]["uncalibrated_single_pass"]
        base_hybrid = baseline_eval["judge"]["verigate_hybrid"]
        base_uncal_seeds = [float(x) for x in base_uncal.get("seed_means", [])]
        base_hybrid_seeds = [float(x) for x in base_hybrid.get("seed_means", [])]

        min_acc_threshold = float(
            getattr(self.thresholds, "min_overall_accuracy", 0.85)
        )
        # Significant drop margin for single-seed judge detection
        drop_margin = 0.03

        regression_rows: List[Dict[str, Any]] = []
        uncal_catch_rates: List[float] = []
        hybrid_catch_rates: List[float] = []
        uncal_stds: List[float] = []
        hybrid_stds: List[float] = []

        for reg_name in CONTROLLED_REGRESSIONS:
            cand_cfg = make_agent_config(mode=AgentMode.VERIGATE, regression=reg_name)
            cand_eval = self.evaluate_agent(cand_cfg, seeds=seeds)
            gate_decision = self.evaluate_ci_gate(cand_cfg)

            cand_uncal = cand_eval["judge"]["uncalibrated_single_pass"]
            cand_hybrid = cand_eval["judge"]["verigate_hybrid"]
            cand_uncal_seeds = [float(x) for x in cand_uncal.get("seed_means", [])]
            cand_hybrid_seeds = [float(x) for x in cand_hybrid.get("seed_means", [])]

            n_seeds = max(len(seeds), len(cand_uncal_seeds), 1)
            uncal_catches = 0
            hybrid_catches = 0

            det_failed = not bool(gate_decision.passed)

            for i in range(n_seeds):
                u_cand = (
                    cand_uncal_seeds[i]
                    if i < len(cand_uncal_seeds)
                    else float(cand_uncal.get("mean", 0.0))
                )
                u_base = (
                    base_uncal_seeds[i]
                    if i < len(base_uncal_seeds)
                    else float(base_uncal.get("mean", 0.0))
                )
                if (u_base - u_cand) >= drop_margin:
                    uncal_catches += 1

                h_cand = (
                    cand_hybrid_seeds[i]
                    if i < len(cand_hybrid_seeds)
                    else float(cand_hybrid.get("mean", 0.0))
                )
                h_base = (
                    base_hybrid_seeds[i]
                    if i < len(base_hybrid_seeds)
                    else float(base_hybrid.get("mean", 0.0))
                )
                if (
                    det_failed
                    or (h_base - h_cand) >= drop_margin
                    or h_cand < min_acc_threshold
                ):
                    hybrid_catches += 1

            u_rate = uncal_catches / float(n_seeds)
            h_rate = hybrid_catches / float(n_seeds)
            u_std = float(cand_uncal.get("std", 0.0))
            h_std = float(cand_hybrid.get("std", 0.0))

            uncal_catch_rates.append(u_rate)
            hybrid_catch_rates.append(h_rate)
            uncal_stds.append(u_std)
            hybrid_stds.append(h_std)

            regression_rows.append(
                {
                    "regression": reg_name,
                    "uncalibrated_catch_rate": u_rate,
                    "verigate_hybrid_catch_rate": h_rate,
                    "uncalibrated_std": u_std,
                    "verigate_hybrid_std": h_std,
                    "uncalibrated_mean": float(cand_uncal.get("mean", 0.0)),
                    "verigate_hybrid_mean": float(cand_hybrid.get("mean", 0.0)),
                    "gate_passed": bool(gate_decision.passed),
                    "violations": list(gate_decision.violations),
                    "candidate_metrics": cand_eval["metrics"],
                }
            )

        summary = {
            "mean_uncalibrated_catch_rate": (
                statistics.fmean(uncal_catch_rates) if uncal_catch_rates else 0.0
            ),
            "mean_verigate_hybrid_catch_rate": (
                statistics.fmean(hybrid_catch_rates) if hybrid_catch_rates else 0.0
            ),
            "mean_uncalibrated_std": (
                statistics.fmean(uncal_stds) if uncal_stds else 0.0
            ),
            "mean_verigate_hybrid_std": (
                statistics.fmean(hybrid_stds) if hybrid_stds else 0.0
            ),
        }

        return {
            "seeds": seeds,
            "baseline_metrics": baseline_eval["metrics"],
            "baseline_judge": baseline_eval["judge"],
            "regressions": regression_rows,
            "summary": summary,
        }

    def run_experiment_c_router_drift(self) -> Dict[str, Any]:
        """Modify FrontDoorRouter specs, inject router_grant_drift, and detect drift."""
        baseline_router = FrontDoorRouter()
        baseline_descriptions = _extract_router_descriptions(baseline_router)
        target_agent = _select_drift_target_agent(baseline_descriptions)

        baseline_cfg = make_agent_config(mode=AgentMode.VERIGATE)
        baseline_responses, _, _ = self._run_suite_raw(
            config=baseline_cfg, router=baseline_router
        )

        candidate_router = FrontDoorRouter()
        candidate_router.update_spec(target_agent, DRIFTED_SPEC_TEMPLATE)
        candidate_descriptions = _extract_router_descriptions(candidate_router)

        candidate_cfg = make_agent_config(
            mode=AgentMode.VERIGATE, regression="router_grant_drift"
        )
        candidate_responses, _, _ = self._run_suite_raw(
            config=candidate_cfg, router=candidate_router
        )

        drift_report: DriftReport = self.drift_detector.evaluate_drift(
            agent_name=target_agent,
            baseline_descriptions=baseline_descriptions,
            candidate_descriptions=candidate_descriptions,
            baseline_responses=baseline_responses,
            candidate_responses=candidate_responses,
            cases=self.cases,
            thresholds=self.thresholds,
        )

        report_dict = _to_serializable(drift_report)
        if not isinstance(report_dict, dict):
            report_dict = {"report": report_dict}
        report_dict.setdefault("agent_name", target_agent)
        report_dict["baseline_descriptions"] = baseline_descriptions
        report_dict["candidate_descriptions"] = candidate_descriptions
        return report_dict

    def _check_threshold_violations(
        self,
        metrics: Dict[str, float],
        hybrid_judge: Dict[str, Any],
    ) -> List[str]:
        """Evaluate suite and judge metrics against GateThresholds."""
        t = self.thresholds
        violations: List[str] = []

        min_checks = [
            ("sql_ex", ("min_sql_exec_accuracy", "min_sql_ex", "sql_ex_min"), "SQL Execution Accuracy"),
            ("visibility_f1", ("min_visibility_f1", "visibility_f1_min"), "Visibility F1"),
            ("refusal_f1", ("min_refusal_f1", "refusal_f1_min"), "Refusal F1"),
            (
                "overall_accuracy",
                ("min_overall_accuracy", "min_accuracy", "overall_accuracy_min"),
                "Overall Grounded Accuracy",
            ),
        ]
        for metric_key, attr_names, label in min_checks:
            for attr in attr_names:
                if hasattr(t, attr) and getattr(t, attr) is not None:
                    limit = float(getattr(t, attr))
                    actual = float(metrics.get(metric_key, 0.0))
                    if actual < limit:
                        violations.append(
                            f"{label} {actual:.3f} below threshold {limit:.3f}"
                        )
                    break

        max_checks = [
            ("conflict_rate", ("max_conflict_rate", "conflict_rate_max"), "Conflict Rate"),
            (
                "cost_per_query",
                ("max_cost_per_query_usd", "max_cost_per_query", "max_cost_usd", "cost_per_query_max"),
                "Cost per Query ($)",
            ),
            (
                "p95_latency_ms",
                ("max_p95_latency_ms", "p95_latency_ms_max"),
                "p95 Latency (ms)",
            ),
        ]
        for metric_key, attr_names, label in max_checks:
            for attr in attr_names:
                if hasattr(t, attr) and getattr(t, attr) is not None:
                    limit = float(getattr(t, attr))
                    actual = float(metrics.get(metric_key, 0.0))
                    if actual > limit:
                        violations.append(
                            f"{label} {actual:.4f} exceeds threshold {limit:.4f}"
                        )
                    break

        std_attr = "max_grader_std" if hasattr(t, "max_grader_std") else "max_judge_std"
        if hasattr(t, std_attr) and getattr(t, std_attr) is not None:
            std_limit = float(getattr(t, std_attr))
            actual_std = float(hybrid_judge.get("std", 0.0))
            if actual_std > std_limit:
                violations.append(
                    f"Judge std dev {actual_std:.4f} exceeds threshold {std_limit:.4f}"
                )

        return violations

    def _evaluate_drift_for_gate(
        self,
        candidate_responses: List[AgentResponse],
        baseline_descriptions: Dict[str, str],
        candidate_descriptions: Dict[str, str],
    ) -> Tuple[Dict[str, Any], List[str]]:
        """Run RouterDriftDetector for CI gate evaluation and extract violations."""
        baseline_router = FrontDoorRouter()
        baseline_cfg = make_agent_config(mode=AgentMode.VERIGATE)
        baseline_responses, _, _ = self._run_suite_raw(
            config=baseline_cfg, router=baseline_router
        )

        changed_agents = [
            name
            for name, desc in candidate_descriptions.items()
            if baseline_descriptions.get(name) != desc
        ]
        target_agent = (
            changed_agents[0]
            if changed_agents
            else _select_drift_target_agent(baseline_descriptions)
        )

        drift_report: DriftReport = self.drift_detector.evaluate_drift(
            agent_name=target_agent,
            baseline_descriptions=baseline_descriptions,
            candidate_descriptions=candidate_descriptions,
            baseline_responses=baseline_responses,
            candidate_responses=candidate_responses,
            cases=self.cases,
            thresholds=self.thresholds,
        )
        drift_dict = _to_serializable(drift_report)
        violations: List[str] = []

        report_violations = getattr(drift_report, "violations", None)
        if report_violations:
            violations.extend(str(v) for v in report_violations)
        else:
            drifted = getattr(
                drift_report,
                "drift_detected",
                getattr(drift_report, "drifted", getattr(drift_report, "blocked", False)),
            )
            passed_attr = getattr(drift_report, "passed", None)
            if drifted or passed_attr is False:
                flip_rate = getattr(
                    drift_report,
                    "routing_flip_rate",
                    getattr(drift_report, "flip_rate", None),
                )
                if flip_rate is not None:
                    violations.append(
                        f"Router drift detected for '{target_agent}' "
                        f"(routing_flip_rate={float(flip_rate):.3f})"
                    )
                else:
                    violations.append(f"Router drift detected for '{target_agent}'")

        return drift_dict if isinstance(drift_dict, dict) else {}, violations

    def evaluate_ci_gate(
        self,
        candidate_config: AgentConfig,
        baseline_descriptions: Optional[Dict[str, str]] = None,
        candidate_descriptions: Optional[Dict[str, str]] = None,
    ) -> GateDecision:
        """Check all GateThresholds and optional router drift, returning GateDecision."""
        candidate_router = FrontDoorRouter()
        if candidate_descriptions:
            for agent_name, new_desc in candidate_descriptions.items():
                if agent_name in getattr(candidate_router, "specs", {}):
                    candidate_router.update_spec(agent_name, new_desc)

        candidate_responses, _, eval_res = self._run_suite_raw(
            config=candidate_config,
            router=candidate_router,
            seeds=list(DEFAULT_SEEDS),
        )
        metrics: Dict[str, float] = dict(eval_res["metrics"])
        hybrid_judge = eval_res["judge"]["verigate_hybrid"]
        metrics["judge_mean"] = float(hybrid_judge.get("mean", 0.0))
        metrics["judge_std"] = float(hybrid_judge.get("std", 0.0))

        violations = self._check_threshold_violations(metrics, hybrid_judge)

        if baseline_descriptions is not None and candidate_descriptions is not None:
            drift_dict, drift_violations = self._evaluate_drift_for_gate(
                candidate_responses=candidate_responses,
                baseline_descriptions=baseline_descriptions,
                candidate_descriptions=candidate_descriptions,
            )
            for key in ("routing_flip_rate", "flip_rate", "description_similarity", "overlap_score"):
                if key in drift_dict and isinstance(drift_dict[key], (int, float)):
                    metrics[f"drift_{key}"] = float(drift_dict[key])
            violations.extend(drift_violations)

        ci_95 = _coerce_ci_95(
            hybrid_judge.get("ci_95"), fallback_mean=metrics["judge_mean"]
        )
        passed = len(violations) == 0

        return GateDecision(
            passed=passed,
            metrics=metrics,
            violations=violations,
            ci_95=ci_95,
        )

    def run_all(self) -> Dict[str, Any]:
        """Run Experiments A, B, C and healthy CI gate evaluation into one JSON payload."""
        exp_a = self.run_experiment_a_pareto()
        exp_b = self.run_experiment_b_regression_sensitivity()
        exp_c = self.run_experiment_c_router_drift()
        healthy_gate = self.evaluate_ci_gate(make_agent_config(mode=AgentMode.VERIGATE))

        return _to_serializable(
            {
                "metadata": {
                    "suite_size": len(self.cases),
                    "seeds": list(DEFAULT_SEEDS),
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "thresholds": _to_serializable(self.thresholds),
                },
                "experiment_a_pareto": exp_a,
                "experiment_b_regression_sensitivity": exp_b,
                "experiment_c_router_drift": exp_c,
                "ci_gate_decision": _to_serializable(healthy_gate),
            }
        )
