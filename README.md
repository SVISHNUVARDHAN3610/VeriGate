# VeriGate (`verigate-agent-eval`)

Deploy-blocking CI/CD evaluation, router-drift detection, and cost-quality Pareto gating for grounded enterprise AI agents.

VeriGate evaluates federated SQL + hybrid RAG agents against a 60-case golden benchmark covering SQL execution accuracy, RBAC visibility/grant enforcement, safe abstention/refusal, citation conflict detection, and front-door router spec drift. Pull requests that breach quality, governance, latency, cost, or routing stability thresholds fail with exit code `1` before deployment.

## Architecture Overview

```text
Golden Suite (60 cases: SQL, RBAC Visibility, Policy RAG, Abstention)
        │
        ▼
┌────────────────────────────────────────────────────────────────────┐
│  FrontDoorRouter ──► GroundedEnterpriseAgent (Naive / Deep / VG)   │
│        │                   ├── FederatedSQLEngine                  │
│        │                   └── HybridRAGIndex                      │
└────────┼───────────────────────────────────────────────────────────┘
         ▼
┌────────────────────────────────────────────────────────────────────┐
│  Verification & Gating Pipeline (ExperimentRunner)                 │
│   1. DeterministicVerifier  -> SQL EX, Visibility F1, Refusal F1,  │
│                                Conflict Rate, Overall Accuracy     │
│   2. VarianceCalibratedJudge -> 5-seed hybrid judge + 95% CI       │
│   3. RouterDriftDetector    -> Spec overlap & routing flip checks  │
│   4. GateThresholds         -> Deploy-blocking GateDecision (0/1)  │
└────────────────────────────────────────────────────────────────────┘
         │
         ▼
   CLI & Reports (`results.json`, `pareto.png`, `report.md`, `report.html`)
```

### Enterprise & Starburst Engineering Context

In federated analytics platforms (such as Starburst / Trino lakehouse environments), enterprise AI agents operate across heterogeneous catalogs, row/column-level access controls (RBAC grants), and internal governance documentation. Silent regressions—such as dropping a visibility check, aliasing a metric column incorrectly, truncating system prompts, or broadening a sub-agent's router description—create security leaks or misrouted queries that single-pass LLM judges routinely miss due to grader variance.

VeriGate addresses this by combining:
- **Deterministic domain verifiers** for SQL execution equivalence, RBAC visibility compliance, refusal discipline, and citation conflicts.
- **Multi-seed variance-calibrated judging** (`verigate_hybrid`) with 95% confidence intervals to separate genuine regressions from grader noise.
- **Selective escalation** (`VERIGATE` mode) to sit on the cost-quality Pareto frontier between `NAIVE` and `ALWAYS_DEEP`.
- **Router spec drift detection** to catch overly broad agent descriptions before they hijack grants or catalog queries in production.

## Quickstart

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

### Run Unit Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

## CLI Commands

All commands work via the installed `verigate` console script or `python -m verigate.cli`.

### 1. Run Full Benchmark Suite & Generate Reports

Executes Experiments A (Cost-Quality Pareto), B (Controlled Regression Sensitivity across 5 seeds), and C (Router Spec Drift), then writes `results.json`, `pareto.png`, `report.md`, and `report.html`:

```bash
verigate run --output-dir ./reports
```

### 2. Run Deploy-Blocking CI/CD Gate

Evaluates a candidate agent configuration against `GateThresholds` and exits `0` on `PASS` or `1` on `FAIL`:

```bash
# Healthy candidate (expected exit 0)
verigate gate --mode verigate --output-json gate.json

# Simulated regression (expected exit 1 with exact violations)
verigate gate --mode verigate --regression drop_visibility_check --output-json gate-broken.json
```

### 3. Side-by-Side PR Gate Demo

Runs a Healthy PR (`PASS`, exit `0`) alongside a Broken PR (`drop_visibility_check` + router spec drift -> `BLOCKED`, exit `1`):

```bash
verigate demo-pr
```

## Optional Backends & Live Providers

### Enabling DuckDB & `sqlglot`

VeriGate runs out of the box with zero external database dependencies using Python's built-in engine. To enable DuckDB execution and `sqlglot` AST parsing/transpilation:

```bash
pip install -e ".[duckdb]"
```

### Connecting Live LLM Providers

The default evaluation harness runs deterministically offline for reproducible CI/CD gating. To benchmark a live provider (e.g., OpenAI, Anthropic, or Vertex AI) against the same `DeterministicVerifier`, `VarianceCalibratedJudge`, and `RouterDriftDetector` pipeline, pass your provider-backed `AgentConfig` or subclass `GroundedEnterpriseAgent` and invoke `ExperimentRunner.evaluate_ci_gate(candidate_config)` with provider credentials supplied via environment variables in your CI runner.

## CI/CD Integration

A ready-to-use GitHub Actions workflow is included at `.github/workflows/verigate-gate.yml`. On every pull request to `main`, it installs dependencies, runs the `unittest` suite, executes `python -m verigate.cli gate --mode verigate --output-json gate-decision.json`, and uploads the JSON gate decision artifact.
