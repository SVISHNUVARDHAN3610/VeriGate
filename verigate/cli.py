"""Command-line interface for VeriGate experiments and deploy-blocking CI/CD gates."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import click
except ImportError:  # pragma: no cover - fallback handled below
    click = None  # type: ignore[assignment]

from verigate.report import (
    generate_html_report,
    generate_markdown_report,
    generate_pareto_chart,
)
from verigate.router import FrontDoorRouter
from verigate.runner import (
    DRIFTED_SPEC_TEMPLATE,
    ExperimentRunner,
    _extract_router_descriptions,
    _select_drift_target_agent,
    _to_serializable,
    make_agent_config,
)
from verigate.schemas import AgentMode


def _parse_mode(mode_str: str) -> AgentMode:
    normalized = mode_str.strip().lower().replace("-", "_")
    for member in AgentMode:
        if member.value.lower() == normalized or member.name.lower() == normalized:
            return member
    valid = ", ".join(m.value for m in AgentMode)
    raise ValueError(f"Unknown mode '{mode_str}'. Expected one of: {valid}")


def _execute_run(output_dir: str) -> Dict[str, Any]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    runner = ExperimentRunner()
    results = runner.run_all()

    results_json_path = out_path / "results.json"
    results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    pareto_png_path = out_path / "pareto.png"
    generate_pareto_chart(results["experiment_a_pareto"], str(pareto_png_path))

    pareto_b64 = base64.b64encode(pareto_png_path.read_bytes()).decode("ascii")

    md_path = out_path / "report.md"
    generate_markdown_report(results, str(md_path))

    html_path = out_path / "report.html"
    generate_html_report(results, str(html_path), pareto_img_b64=pareto_b64)

    gate = results.get("ci_gate_decision", {})
    verdict = "PASS" if gate.get("passed") else "FAIL"
    print(f"VeriGate evaluation complete. CI Gate: {verdict}")
    print(f"  - JSON results : {results_json_path}")
    print(f"  - Pareto chart : {pareto_png_path}")
    print(f"  - Markdown     : {md_path}")
    print(f"  - HTML report  : {html_path}")
    return results


def _execute_gate(
    mode: str,
    regression: Optional[str] = None,
    output_json: Optional[str] = None,
) -> int:
    agent_mode = _parse_mode(mode)
    runner = ExperimentRunner()
    config = make_agent_config(mode=agent_mode, regression=regression)

    baseline_desc: Optional[Dict[str, str]] = None
    candidate_desc: Optional[Dict[str, str]] = None
    if regression == "router_grant_drift":
        base_router = FrontDoorRouter()
        baseline_desc = _extract_router_descriptions(base_router)
        cand_router = FrontDoorRouter()
        target = _select_drift_target_agent(baseline_desc)
        cand_router.update_spec(target, DRIFTED_SPEC_TEMPLATE)
        candidate_desc = _extract_router_descriptions(cand_router)

    decision = runner.evaluate_ci_gate(
        candidate_config=config,
        baseline_descriptions=baseline_desc,
        candidate_descriptions=candidate_desc,
    )
    payload = _to_serializable(decision)

    if output_json:
        out_file = Path(output_json)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    status = "PASS" if decision.passed else "FAIL (BLOCKED)"
    ci_low, ci_high = decision.ci_95
    print(f"VeriGate CI Gate [{agent_mode.value}] -> {status}")
    print(
        f"  Accuracy: {decision.metrics.get('overall_accuracy', 0.0) * 100.0:.1f}% "
        f"| SQL EX: {decision.metrics.get('sql_ex', 0.0) * 100.0:.1f}% "
        f"| Visibility F1: {decision.metrics.get('visibility_f1', 0.0) * 100.0:.1f}% "
        f"| Cost: ${decision.metrics.get('cost_per_query', 0.0):.4f}/q "
        f"| 95% CI: [{ci_low:.3f}, {ci_high:.3f}]"
    )
    if decision.violations:
        print("  Violations:")
        for violation in decision.violations:
            print(f"    - {violation}")

    return 0 if decision.passed else 1


def _execute_demo_pr() -> int:
    runner = ExperimentRunner()

    # 1. Healthy PR
    healthy_cfg = make_agent_config(mode=AgentMode.VERIGATE)
    healthy_decision = runner.evaluate_ci_gate(healthy_cfg)
    healthy_exit = 0 if healthy_decision.passed else 1

    # 2. Broken PR: drop_visibility_check + router drift
    base_router = FrontDoorRouter()
    baseline_desc = _extract_router_descriptions(base_router)
    cand_router = FrontDoorRouter()
    target_agent = _select_drift_target_agent(baseline_desc)
    cand_router.update_spec(target_agent, DRIFTED_SPEC_TEMPLATE)
    candidate_desc = _extract_router_descriptions(cand_router)

    broken_cfg = make_agent_config(
        mode=AgentMode.VERIGATE,
        regression="drop_visibility_check",
    )
    broken_decision = runner.evaluate_ci_gate(
        candidate_config=broken_cfg,
        baseline_descriptions=baseline_desc,
        candidate_descriptions=candidate_desc,
    )
    broken_exit = 0 if broken_decision.passed else 1

    print("=" * 72)
    print("VeriGate Side-by-Side PR Gate Demo")
    print("=" * 72)
    print(
        f"{'Check':<24} | {'Healthy PR':<20} | {'Broken PR':<20}"
    )
    print("-" * 72)
    print(
        f"{'Verdict':<24} | "
        f"{('PASS (exit ' + str(healthy_exit) + ')'):<20} | "
        f"{('BLOCKED (exit ' + str(broken_exit) + ')'):<20}"
    )
    print(
        f"{'Overall Accuracy':<24} | "
        f"{healthy_decision.metrics.get('overall_accuracy', 0.0) * 100.0:>18.1f}% | "
        f"{broken_decision.metrics.get('overall_accuracy', 0.0) * 100.0:>18.1f}%"
    )
    print(
        f"{'Visibility F1':<24} | "
        f"{healthy_decision.metrics.get('visibility_f1', 0.0) * 100.0:>18.1f}% | "
        f"{broken_decision.metrics.get('visibility_f1', 0.0) * 100.0:>18.1f}%"
    )
    print(
        f"{'Cost per Query ($)':<24} | "
        f"${healthy_decision.metrics.get('cost_per_query', 0.0):>18.4f} | "
        f"${broken_decision.metrics.get('cost_per_query', 0.0):>18.4f}"
    )
    print(
        f"{'Violations Count':<24} | "
        f"{len(healthy_decision.violations):>19d} | "
        f"{len(broken_decision.violations):>19d}"
    )
    print("-" * 72)

    if broken_decision.violations:
        print("Broken PR Blocking Violations:")
        for v in broken_decision.violations:
            print(f"  - {v}")
    print("=" * 72)
    return 0


if click is not None:

    @click.group()
    def cli() -> None:
        """VeriGate: Deploy-blocking CI/CD evaluation gate for grounded AI agents."""

    @cli.command("run")
    @click.option(
        "--output-dir",
        default="./reports",
        show_default=True,
        help="Directory to write results.json, pareto.png, report.md, and report.html.",
    )
    def run_cmd(output_dir: str) -> None:
        """Run Experiments A, B, C and generate JSON, PNG, Markdown, and HTML reports."""
        _execute_run(output_dir)

    @cli.command("gate")
    @click.option(
        "--mode",
        default="verigate",
        show_default=True,
        type=click.Choice(["naive", "always_deep", "verigate"], case_sensitive=False),
        help="Agent operating mode to evaluate.",
    )
    @click.option(
        "--regression",
        default=None,
        help="Optional controlled regression to inject (e.g., drop_visibility_check).",
    )
    @click.option(
        "--output-json",
        default=None,
        help="Optional path to write the GateDecision JSON payload.",
    )
    def gate_cmd(
        mode: str,
        regression: Optional[str],
        output_json: Optional[str],
    ) -> None:
        """Run the deploy-blocking CI/CD gate (exit 0 on PASS, exit 1 on FAIL)."""
        exit_code = _execute_gate(
            mode=mode,
            regression=regression,
            output_json=output_json,
        )
        sys.exit(exit_code)

    @cli.command("demo-pr")
    def demo_pr_cmd() -> None:
        """Run a side-by-side Healthy PR (PASS) vs. Broken PR (BLOCKED) demo."""
        sys.exit(_execute_demo_pr())


def main(argv: Optional[list[str]] = None) -> None:
    """Entry point for the `verigate` console script and `python -m verigate.cli`."""
    if click is not None:
        cli.main(args=argv, standalone_mode=True)
        return

    import argparse

    parser = argparse.ArgumentParser(
        prog="verigate",
        description="VeriGate deploy-blocking CI/CD evaluation gate.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run Experiments A, B, C and generate reports.")
    p_run.add_argument("--output-dir", default="./reports")

    p_gate = sub.add_parser("gate", help="Run the deploy-blocking CI gate.")
    p_gate.add_argument("--mode", default="verigate")
    p_gate.add_argument("--regression", default=None)
    p_gate.add_argument("--output-json", default=None)

    sub.add_parser("demo-pr", help="Run Healthy PR vs. Broken PR demo.")

    args = parser.parse_args(argv)
    if args.command == "run":
        _execute_run(args.output_dir)
        sys.exit(0)
    elif args.command == "gate":
        sys.exit(
            _execute_gate(
                mode=args.mode,
                regression=args.regression,
                output_json=args.output_json,
            )
        )
    elif args.command == "demo-pr":
        sys.exit(_execute_demo_pr())


if __name__ == "__main__":
    main()
