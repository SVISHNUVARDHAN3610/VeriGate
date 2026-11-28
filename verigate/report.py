"""Chart, Markdown, and self-contained HTML report generation for VeriGate."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


MODE_STYLES: Dict[str, Dict[str, Any]] = {
    "naive": {
        "label": "Naive",
        "color": "#64748b",
        "marker": "o",
        "size": 110,
    },
    "always_deep": {
        "label": "Always-Deep",
        "color": "#d97706",
        "marker": "s",
        "size": 115,
    },
    "verigate": {
        "label": "VeriGate",
        "color": "#0f766e",
        "marker": "*",
        "size": 240,
    },
}


def _fmt_pct(val: Any) -> str:
    try:
        return f"{float(val) * 100.0:.1f}%"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_num(val: Any, decimals: int = 3) -> str:
    try:
        return f"{float(val):.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_usd(val: Any) -> str:
    try:
        return f"${float(val):.4f}"
    except (TypeError, ValueError):
        return "N/A"


def _extract_pareto_rows(pareto_results: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "table" in pareto_results and isinstance(pareto_results["table"], list):
        return pareto_results["table"]
    if (
        "experiment_a_pareto" in pareto_results
        and isinstance(pareto_results["experiment_a_pareto"], dict)
    ):
        return pareto_results["experiment_a_pareto"].get("table", [])
    return []


def _compute_pareto_frontier(
    points: List[Tuple[float, float]]
) -> List[Tuple[float, float]]:
    """Return non-dominated (cost, accuracy_pct) points sorted by ascending cost."""
    sorted_pts = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier: List[Tuple[float, float]] = []
    best_acc = -1.0
    for cost, acc in sorted_pts:
        if acc > best_acc:
            frontier.append((cost, acc))
            best_acc = acc
    return frontier


def generate_pareto_chart(pareto_results: Dict[str, Any], output_path: str) -> str:
    """Plot Cost per Query ($) vs. Overall Grounded Accuracy (%) as PNG or SVG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = _extract_pareto_rows(pareto_results)

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    points: List[Tuple[float, float]] = []
    costs: List[float] = []

    for row in rows:
        mode_key = str(row.get("mode", "")).lower()
        style = MODE_STYLES.get(
            mode_key,
            {
                "label": mode_key.replace("_", " ").title(),
                "color": "#2563eb",
                "marker": "D",
                "size": 110,
            },
        )
        cost = float(row.get("cost_per_query", 0.0))
        acc_pct = float(row.get("overall_accuracy", 0.0)) * 100.0
        points.append((cost, acc_pct))
        costs.append(cost)

        ax.scatter(
            [cost],
            [acc_pct],
            label=style["label"],
            color=style["color"],
            marker=style["marker"],
            s=style["size"],
            edgecolors="#0f172a",
            linewidths=0.9,
            zorder=4,
        )
        ax.annotate(
            f"{style['label']}\n${cost:.4f} | {acc_pct:.1f}%",
            xy=(cost, acc_pct),
            xytext=(0, 12 if acc_pct < 92 else -28),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold" if mode_key == "verigate" else "normal",
            color="#0f172a",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="#ffffff",
                edgecolor="#cbd5e1",
                alpha=0.92,
            ),
            zorder=5,
        )

    frontier = _compute_pareto_frontier(points)
    if len(frontier) >= 2:
        fx, fy = zip(*frontier)
        ax.plot(
            fx,
            fy,
            linestyle="--",
            color="#0f766e",
            linewidth=1.5,
            alpha=0.75,
            label="Pareto Frontier",
            zorder=3,
        )

    positive_costs = [c for c in costs if c > 0.0]
    if (
        len(positive_costs) == len(costs)
        and len(positive_costs) >= 2
        and (max(positive_costs) / min(positive_costs)) >= 3.0
    ):
        ax.set_xscale("log")
        ax.set_xlabel("Cost per Query ($ USD, log scale)", fontsize=10, fontweight="bold", color="#1e293b")
    else:
        ax.set_xlabel("Cost per Query ($ USD)", fontsize=10, fontweight="bold", color="#1e293b")

    ax.set_ylabel("Overall Grounded Accuracy (%)", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_ylim(0, 108)
    ax.grid(True, which="both", linestyle=":", linewidth=0.8, color="#cbd5e1", alpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")

    ax.set_title(
        "VeriGate Cost-Quality Pareto Frontier",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        pad=12,
    )
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", loc="lower right")

    fig.tight_layout()
    fig.savefig(str(out), bbox_inches="tight")
    plt.close(fig)
    return str(out.resolve())


def generate_markdown_report(results: Dict[str, Any], output_path: str) -> str:
    """Write a scannable Markdown report strictly formatting computed results."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = results.get("metadata", {})
    exp_a = results.get("experiment_a_pareto", {})
    exp_b = results.get("experiment_b_regression_sensitivity", {})
    exp_c = results.get("experiment_c_router_drift", {})
    gate = results.get("ci_gate_decision", {})

    gate_passed = bool(gate.get("passed", False))
    verdict = "PASS" if gate_passed else "FAIL (BLOCKED)"
    ci_95 = gate.get("ci_95", [0.0, 0.0])
    ci_str = (
        f"[{float(ci_95[0]):.3f}, {float(ci_95[1]):.3f}]"
        if isinstance(ci_95, (list, tuple)) and len(ci_95) == 2
        else "N/A"
    )

    lines: List[str] = [
        "# VeriGate Evaluation & CI/CD Gate Report",
        "",
        f"- **CI Gate Verdict:** {verdict}",
        f"- **Golden Suite Size:** {meta.get('suite_size', exp_a.get('num_cases', 'N/A'))} cases",
        f"- **Multi-Seed Grader 95% CI:** {ci_str}",
        f"- **Generated (UTC):** {meta.get('generated_at_utc', 'N/A')}",
        "",
    ]

    violations = gate.get("violations", [])
    if violations:
        lines.append("## CI Gate Violations")
        lines.append("")
        for v in violations:
            lines.append(f"- {v}")
        lines.append("")

    # Experiment A
    lines.extend(
        [
            "## Experiment A: Cost-Quality Pareto Comparison",
            "",
            "| Mode | SQL EX | Visibility F1 | Refusal F1 | Conflict Rate | Overall Accuracy | Cost/Query ($) | p95 Latency (ms) | Escalation Rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in exp_a.get("table", []):
        lines.append(
            f"| {row.get('mode', '')} "
            f"| {_fmt_pct(row.get('sql_ex'))} "
            f"| {_fmt_pct(row.get('visibility_f1'))} "
            f"| {_fmt_pct(row.get('refusal_f1'))} "
            f"| {_fmt_pct(row.get('conflict_rate'))} "
            f"| {_fmt_pct(row.get('overall_accuracy'))} "
            f"| {_fmt_usd(row.get('cost_per_query'))} "
            f"| {_fmt_num(row.get('p95_latency_ms'), 1)} "
            f"| {_fmt_pct(row.get('escalation_rate'))} |"
        )
    comp = exp_a.get("comparisons", {})
    if comp:
        lines.extend(
            [
                "",
                f"- **VeriGate vs. Always-Deep Cost Reduction:** {_fmt_num(comp.get('verigate_vs_always_deep_cost_reduction_pct'), 1)}%",
                f"- **VeriGate vs. Always-Deep Accuracy Delta:** {_fmt_num(float(comp.get('verigate_vs_always_deep_accuracy_delta', 0.0)) * 100.0, 1)} pp",
                f"- **VeriGate vs. Naive Accuracy Gain:** {_fmt_num(float(comp.get('verigate_vs_naive_accuracy_gain', 0.0)) * 100.0, 1)} pp",
            ]
        )

    # Experiment B
    lines.extend(
        [
            "",
            "## Experiment B: Controlled Regression Sensitivity",
            "",
            "| Injected Regression | Uncalibrated Catch Rate | VeriGate Hybrid Catch Rate | Uncalibrated Std Dev | VeriGate Hybrid Std Dev | CI Gate Status |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in exp_b.get("regressions", []):
        status = "PASS" if row.get("gate_passed") else "BLOCKED"
        lines.append(
            f"| `{row.get('regression', '')}` "
            f"| {_fmt_pct(row.get('uncalibrated_catch_rate'))} "
            f"| {_fmt_pct(row.get('verigate_hybrid_catch_rate'))} "
            f"| {_fmt_num(row.get('uncalibrated_std'), 4)} "
            f"| {_fmt_num(row.get('verigate_hybrid_std'), 4)} "
            f"| {status} |"
        )
    b_sum = exp_b.get("summary", {})
    if b_sum:
        lines.extend(
            [
                "",
                f"- **Mean Uncalibrated Catch Rate:** {_fmt_pct(b_sum.get('mean_uncalibrated_catch_rate'))} (mean std: {_fmt_num(b_sum.get('mean_uncalibrated_std'), 4)})",
                f"- **Mean VeriGate Hybrid Catch Rate:** {_fmt_pct(b_sum.get('mean_verigate_hybrid_catch_rate'))} (mean std: {_fmt_num(b_sum.get('mean_verigate_hybrid_std'), 4)})",
            ]
        )

    # Experiment C
    lines.extend(
        [
            "",
            "## Experiment C: Router Spec Drift Diagnostics",
            "",
            f"- **Target Agent:** `{exp_c.get('agent_name', 'N/A')}`",
        ]
    )
    for key, label in (
        ("drift_detected", "Drift Detected"),
        ("embedding_cosine_drift", "Embedding Cosine Drift"),
        ("tool_js_divergence", "Tool JS Divergence"),
        ("routing_accuracy_before", "Routing Accuracy (Before)"),
        ("routing_accuracy_after", "Routing Accuracy (After)"),
    ):
        if key in exp_c:
            val = exp_c[key]
            if isinstance(val, bool):
                lines.append(f"- **{label}:** {'Yes' if val else 'No'}")
            elif isinstance(val, (int, float)):
                lines.append(f"- **{label}:** {_fmt_num(val, 4)}")
            else:
                lines.append(f"- **{label}:** {val}")

    c_violations = exp_c.get("details") or exp_c.get("violations", [])
    if c_violations:
        lines.append("- **Drift Violations:**")
        for v in c_violations:
            lines.append(f"  - {v}")

    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return str(out.resolve())


def generate_html_report(
    results: Dict[str, Any],
    output_path: str,
    pareto_img_b64: Optional[str] = None,
) -> str:
    """Write a self-contained HTML report with KPI cards, tables, drift diagnostics, and chart."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = results.get("metadata", {})
    exp_a = results.get("experiment_a_pareto", {})
    exp_b = results.get("experiment_b_regression_sensitivity", {})
    exp_c = results.get("experiment_c_router_drift", {})
    gate = results.get("ci_gate_decision", {})

    gate_passed = bool(gate.get("passed", False))
    badge_class = "badge-pass" if gate_passed else "badge-fail"
    badge_text = "PASS" if gate_passed else "BLOCKED"

    vg_row = next(
        (r for r in exp_a.get("table", []) if str(r.get("mode", "")).lower() == "verigate"),
        {},
    )
    b_sum = exp_b.get("summary", {})
    ci_95 = gate.get("ci_95", [0.0, 0.0])
    ci_str = (
        f"[{float(ci_95[0]):.3f}, {float(ci_95[1]):.3f}]"
        if isinstance(ci_95, (list, tuple)) and len(ci_95) == 2
        else "N/A"
    )

    pareto_rows_html = "\n".join(
        f"<tr>"
        f"<td><strong>{html.escape(str(r.get('mode', '')))}</strong></td>"
        f"<td>{_fmt_pct(r.get('sql_ex'))}</td>"
        f"<td>{_fmt_pct(r.get('visibility_f1'))}</td>"
        f"<td>{_fmt_pct(r.get('refusal_f1'))}</td>"
        f"<td>{_fmt_pct(r.get('conflict_rate'))}</td>"
        f"<td><strong>{_fmt_pct(r.get('overall_accuracy'))}</strong></td>"
        f"<td>{_fmt_usd(r.get('cost_per_query'))}</td>"
        f"<td>{_fmt_num(r.get('p95_latency_ms'), 1)}</td>"
        f"<td>{_fmt_pct(r.get('escalation_rate'))}</td>"
        f"</tr>"
        for r in exp_a.get("table", [])
    )

    reg_rows_html = "\n".join(
        f"<tr>"
        f"<td><code>{html.escape(str(r.get('regression', '')))}</code></td>"
        f"<td>{_fmt_pct(r.get('uncalibrated_catch_rate'))}</td>"
        f"<td><strong>{_fmt_pct(r.get('verigate_hybrid_catch_rate'))}</strong></td>"
        f"<td>{_fmt_num(r.get('uncalibrated_std'), 4)}</td>"
        f"<td>{_fmt_num(r.get('verigate_hybrid_std'), 4)}</td>"
        f"<td><span class='{'badge-pass' if r.get('gate_passed') else 'badge-fail'}'>"
        f"{'PASS' if r.get('gate_passed') else 'BLOCKED'}</span></td>"
        f"</tr>"
        for r in exp_b.get("regressions", [])
    )

    drift_items: List[str] = [
        f"<li><strong>Target Agent:</strong> <code>{html.escape(str(exp_c.get('agent_name', 'N/A')))}</code></li>"
    ]
    for key, label in (
        ("drift_detected", "Drift Detected"),
        ("embedding_cosine_drift", "Embedding Cosine Drift"),
        ("tool_js_divergence", "Tool JS Divergence"),
        ("routing_accuracy_before", "Routing Accuracy (Before)"),
        ("routing_accuracy_after", "Routing Accuracy (After)"),
    ):
        if key in exp_c:
            val = exp_c[key]
            val_str = (
                ("Yes" if val else "No")
                if isinstance(val, bool)
                else (_fmt_num(val, 4) if isinstance(val, (int, float)) else html.escape(str(val)))
            )
            drift_items.append(f"<li><strong>{label}:</strong> {val_str}</li>")

    for v in (exp_c.get("details") or exp_c.get("violations", [])):
        drift_items.append(f"<li><strong>Violation:</strong> {html.escape(str(v))}</li>")

    chart_section = ""
    if pareto_img_b64:
        chart_section = (
            "<div class='chart-card'>"
            "<h3>Pareto Frontier Visualization</h3>"
            f"<img src='data:image/png;base64,{pareto_img_b64}' alt='VeriGate Cost-Quality Pareto Chart' />"
            "</div>"
        )

    violations_html = ""
    if gate.get("violations"):
        v_items = "".join(
            f"<li>{html.escape(str(v))}</li>" for v in gate.get("violations", [])
        )
        violations_html = (
            "<div class='alert-box'>"
            "<strong>CI Gate Violations</strong>"
            f"<ul>{v_items}</ul>"
            "</div>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>VeriGate Evaluation &amp; CI/CD Gate Report</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #0f766e;
      --pass-bg: #dcfce7;
      --pass-fg: #166534;
      --fail-bg: #fee2e2;
      --fail-fg: #991b1b;
    }}
    body {{
      margin: 0;
      padding: 32px 20px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.55;
    }}
    .container {{ max-width: 1080px; margin: 0 auto; }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 24px;
      padding-bottom: 16px;
      border-bottom: 2px solid var(--border);
    }}
    .header h1 {{ margin: 0; font-size: 1.75rem; }}
    .subtitle {{ color: var(--muted); font-size: 0.92rem; margin-top: 4px; }}
    .badge-pass, .badge-fail {{
      display: inline-block;
      padding: 4px 12px;
      border-radius: 999px;
      font-weight: 700;
      font-size: 0.82rem;
      letter-spacing: 0.04em;
    }}
    .badge-pass {{ background: var(--pass-bg); color: var(--pass-fg); }}
    .badge-fail {{ background: var(--fail-bg); color: var(--fail-fg); }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin-bottom: 24px;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
    }}
    .kpi-label {{ font-size: 0.82rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-value {{ font-size: 1.55rem; font-weight: 700; margin-top: 6px; color: var(--text); }}
    .kpi-sub {{ font-size: 0.82rem; color: var(--muted); margin-top: 4px; }}
    .card, .chart-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 20px;
      margin-bottom: 20px;
    }}
    .card h2, .chart-card h3 {{ margin-top: 0; font-size: 1.15rem; }}
    .chart-card img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ padding: 10px 8px; border-bottom: 1px solid var(--border); text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ background: #f1f5f9; color: #334155; font-weight: 600; }}
    code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 0.85em; }}
    .alert-box {{
      background: var(--fail-bg);
      color: var(--fail-fg);
      border: 1px solid #fecaca;
      border-radius: 8px;
      padding: 14px 18px;
      margin-bottom: 20px;
    }}
    ul {{ margin: 8px 0 0 18px; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1>VeriGate Evaluation &amp; CI/CD Gate Report</h1>
        <div class="subtitle">
          Suite Size: {html.escape(str(meta.get('suite_size', exp_a.get('num_cases', 'N/A'))))} cases
          &middot; Generated (UTC): {html.escape(str(meta.get('generated_at_utc', 'N/A')))}
        </div>
      </div>
      <div><span class="{badge_class}">CI GATE: {badge_text}</span></div>
    </div>

    {violations_html}

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">VeriGate Accuracy</div>
        <div class="kpi-value">{_fmt_pct(vg_row.get('overall_accuracy'))}</div>
        <div class="kpi-sub">95% CI: {html.escape(ci_str)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Cost per Query</div>
        <div class="kpi-value">{_fmt_usd(vg_row.get('cost_per_query'))}</div>
        <div class="kpi-sub">Escalation: {_fmt_pct(vg_row.get('escalation_rate'))}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Regression Catch Rate</div>
        <div class="kpi-value">{_fmt_pct(b_sum.get('mean_verigate_hybrid_catch_rate'))}</div>
        <div class="kpi-sub">Uncalibrated: {_fmt_pct(b_sum.get('mean_uncalibrated_catch_rate'))}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">p95 Latency</div>
        <div class="kpi-value">{_fmt_num(vg_row.get('p95_latency_ms'), 1)} ms</div>
        <div class="kpi-sub">Conflict Rate: {_fmt_pct(vg_row.get('conflict_rate'))}</div>
      </div>
    </div>

    {chart_section}

    <div class="card">
      <h2>Experiment A: Cost-Quality Pareto Comparison</h2>
      <table>
        <thead>
          <tr>
            <th>Mode</th>
            <th>SQL EX</th>
            <th>Visibility F1</th>
            <th>Refusal F1</th>
            <th>Conflict Rate</th>
            <th>Overall Accuracy</th>
            <th>Cost/Query ($)</th>
            <th>p95 Latency (ms)</th>
            <th>Escalation Rate</th>
          </tr>
        </thead>
        <tbody>
          {pareto_rows_html}
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>Experiment B: Controlled Regression Sensitivity</h2>
      <table>
        <thead>
          <tr>
            <th>Injected Regression</th>
            <th>Uncalibrated Catch Rate</th>
            <th>VeriGate Hybrid Catch Rate</th>
            <th>Uncalibrated Std Dev</th>
            <th>VeriGate Hybrid Std Dev</th>
            <th>CI Gate</th>
          </tr>
        </thead>
        <tbody>
          {reg_rows_html}
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>Experiment C: Router Spec Drift Diagnostics</h2>
      <ul>
        {"".join(drift_items)}
      </ul>
    </div>
  </div>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return str(out.resolve())
