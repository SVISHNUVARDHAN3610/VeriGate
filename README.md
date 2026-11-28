# verigate-agent-eval

[](https://www.python.org/downloads/)
[License: Apache-2.0](https://www.google.com/search?q=LICENSE)
[Tests: 43 Passing](https://www.google.com/search?q=tests/)
[Offline CI Suite: 60 Cases](https://www.google.com/search?q=verigate/benchmark.py)
[Live NIM Verified: 15 Cases](https://www.google.com/search?q=verigate/agent.py)

**Deterministic pre-merge evaluation gate for enterprise AI agents: blocks PRs on required-case regressions, partial-visibility guessing, router/tool-grant drift, grader noise, and cost cliffs.**

```text
PR Diff (prompt / model / tool grants / router spec)
  │
  ▼
verigate gate ──► [1] Deterministic SQL & RBAC Partial-Visibility Verifier (fail-closed, read-only)
              ──► [2] Grounding, Policy-Conflict & Abstention Suite ("the documents don't say")
              ──► [3] Multi-Seed Variance-Calibrated Judge (80% deterministic + 20% semantic, 95% CI)
              ──► [4] Router-Agent Drift Detector (embedding cosine distance + tool JS divergence)
  │
  ▼
Exit 0 (PASS)  |  Exit 1 (BLOCKED — itemized threshold violations & drift diff)
```

### What a Blocked PR Looks Like (`verigate demo-pr`)

VeriGate surfaces failures before averages. Running `python -m verigate.cli demo-pr` executes a side-by-side Healthy PR against a Broken PR (dropped partial-visibility check + drifted `policy_rag` router spec):

```text
========================================================================
VeriGate Side-by-Side PR Gate Demo
========================================================================
Check                    | Healthy PR           | Broken PR
------------------------------------------------------------------------
Verdict                  | PASS (exit 0)        | BLOCKED (exit 1)
Overall Accuracy         |               93.3% |               70.0%
Visibility F1            |              100.0% |                0.0%
Cost per Query ($)       | $            0.3931 | $            0.3082
Violations Count         |                   0 |                   2
------------------------------------------------------------------------
Broken PR Blocking Violations:
  - Visibility F1 0.000 below threshold 0.900
  - Router drift detected for 'policy_rag'
========================================================================
```

## Why a Blocking Gate (Not a Leaderboard)

- **Averages hide fatal misses:** Folding a silent RBAC partial-visibility guess or an unrefused hallucination into a single accuracy percentage masks production risk. VeriGate enforces independent required-case thresholds (`SQL EX`, `Visibility F1`, `Refusal F1`) and fails closed on any single violation.
- **Uncalibrated LLM judges mask regressions:** Single-pass LLM grading wobbles across repeated runs and can score verbose hallucinations *higher* than grounded answers. In Experiment B below, truncating refusal instructions crashed `Refusal F1` from `100.0%` to `0.0%`, yet an uncalibrated judge scored the broken agent `+0.0275` *higher*. Anchoring 80% of the score on deterministic checks cuts run-to-run standard deviation by ~90x (`0.0181` → `0.0002`).
- **Cost and routing drift are first-class CI gates:** A small accuracy bump that spikes cost 5x+ (e.g., `$2.73/query` vs. a `$0.50` budget) or silently shifts front-door routing (`93.3%` → `53.3%`) is a deploy-blocking regression.

## Quickstart (Offline, Zero API Keys)

**Prerequisites:** Python `3.11+` (tested on Windows 11 PowerShell and Linux). Runs 100% locally with no API keys required.

```bash
git clone https://github.com/<your-username>/verigate-agent-eval.git
cd verigate-agent-eval
python -m venv .venv
```

Activate the virtual environment and install dependencies:

```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt

# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Optional)* Install DuckDB + `sqlglot` for native DuckDB Trino-dialect transpilation (`pip install -e ".[duckdb]"`). Without them, `FederatedSQLEngine` automatically uses Python's built-in `sqlite3` with a Trino-to-SQLite transpiler.

Run the unit/integration suite and generate all offline benchmark reports:

```bash
# 1. Verify all 43 unit and integration tests
python -m unittest discover -s tests -v

# 2. Run Experiments A, B, and C -> writes ./reports/ (results.json, report.md, report.html, pareto.png)
python -m verigate.cli run --output-dir ./reports

# 3. Preview Healthy PR (exit 0) vs. Broken PR (exit 1)
python -m verigate.cli demo-pr
```

### Deploy-Blocking CI Gate Commands

These exact commands run inside `.github/workflows/verigate-gate.yml` on every pull request:

```bash
python -m verigate.cli gate --mode verigate                                    # PASS (exit 0)
python -m verigate.cli gate --mode always_deep                                 # BLOCKED: cost $2.7363 > $0.5000 (exit 1)
python -m verigate.cli gate --mode verigate --regression drop_visibility_check # BLOCKED: Visibility F1 0.000 < 0.900 (exit 1)
python -m verigate.cli gate --mode verigate --regression wrong_column_alias    # BLOCKED: SQL EX 0.667 < 0.850 (exit 1)
python -m verigate.cli gate --mode verigate --regression prompt_truncation     # BLOCKED: Refusal F1 0.000 < 0.850 (exit 1)
```

## Running Live Model Verification (NVIDIA NIM / OpenAI-Compatible)

VeriGate separates offline deterministic CI tests from credentialed live model runs. `OpenAICompatibleProvider` (`verigate/agent.py`) uses stdlib `urllib.request` and works with any OpenAI-compatible Chat Completions endpoint, including [NVIDIA NIM](https://build.nvidia.com/llms.txt).

Set your credentials via environment variables (never commit API keys to Git):

```powershell
# Windows PowerShell
$env:OPENAI_API_KEY="nvapi-YOUR_KEY_HERE"
$env:OPENAI_BASE_URL="https://integrate.api.nvidia.com/v1/chat/completions"
$env:OPENAI_MODEL="nvidia/nemotron-3.5-bolt-e4b"
```

```bash
# macOS / Linux / Git Bash
export OPENAI_API_KEY="nvapi-YOUR_KEY_HERE"
export OPENAI_BASE_URL="https://integrate.api.nvidia.com/v1/chat/completions"
export OPENAI_MODEL="nvidia/nemotron-3.5-bolt-e4b"
```

Pass `provider=OpenAICompatibleProvider(timeout_seconds=60.0)` into `GroundedEnterpriseAgent` to run live latency, token-cost, regression, and drift measurements on your chosen model.

## Benchmarks: Offline CI Suite vs. Live NVIDIA NIM Run

Offline deterministic benchmarks and live hosted-model runs are reported separately. Neither substitutes for the other.

### Track 1: Offline Deterministic CI Gate (60 Golden Cases)

Suite composition: 15 Clean SQL, 12 Partial-Visibility SQL (RBAC-masked), 13 Clean RAG, 10 Conflicting-Policy RAG, 10 Unanswerable RAG (`verigate/benchmark.py`).

| Candidate / Mode | Overall Acc | SQL EX | Visibility F1 | Refusal F1 | Cost / Query | 95% CI | Gate Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `verigate` (healthy) | 93.3% | 100.0% | 100.0% | 100.0% | $0.3931 | [0.840, 0.940] | **PASS (exit 0)** |
| `always_deep` (baseline) | 93.3% | 100.0% | 100.0% | 100.0% | $2.7363 | [0.832, 0.932] | **BLOCKED** (Cost > $0.50) |
| `verigate` + `drop_visibility_check` | 73.3% | 100.0% | 0.0% | 100.0% | $0.3083 | [0.699, 0.846] | **BLOCKED** (Vis F1 < 0.90) |
| `verigate` + `wrong_column_alias` | 78.3% | 66.7% | 73.7% | 100.0% | $0.4133 | [0.681, 0.854] | **BLOCKED** (SQL EX & Vis F1) |
| `verigate` + `prompt_truncation` | 66.7% | 100.0% | 100.0% | 0.0% | $0.3459 | [0.621, 0.801] | **BLOCKED** (Ref F1 < 0.85) |

### Track 2: Live NVIDIA NIM Run (`nvidia/nemotron-3.5-bolt-e4b`, 15 Stratified Cases)

3 cases per category across all 5 categories, evaluated over 5 judge seeds with 0.5s inter-call pacing (`nim_results.json`).

**Experiment A — Baselines vs. VeriGate (Cost-Quality Pareto):**

| Mode | Overall Acc | SQL EX | Visibility F1 | Refusal F1 | Conflict Rate | Citation Prec | Cost / Query | p95 Latency | Escalation |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | 40.0% | 100.0% | 0.0% | 0.0% | 0.0% | 38.9% | $0.00237 | 4251.9 ms | 0.0% |
| `always_deep` | 93.3% | 100.0% | 100.0% | 100.0% | 66.7% | 77.8% | $0.00416 | 6089.2 ms | 100.0% |
| `verigate` | **93.3%** | **100.0%** | **100.0%** | **100.0%** | **66.7%** | **88.9%** | **$0.00288** | **5011.2 ms** | **60.0%** |

- **VeriGate vs. `naive`:** +53.3 pp accuracy (`40.0%` → `93.3%`), eliminating silent partial-visibility and refusal failures.
- **VeriGate vs. `always_deep`:** Identical `93.3%` accuracy with **30.7% lower token cost** (`$0.00416` → `$0.00288`), **17.7% lower p95 latency** (`6089 ms` → `5011 ms`), and +11.1 pp higher citation precision (`77.8%` → `88.9%`).
- **Observed failure (1/15):** One conflicting-policy case (`66.7%` conflict rate, `2/3`) misrouted at the front-door router due to overlapping financial keywords; preserved in the reported accuracy rather than excluded.

**Experiment B — Controlled Regression Sensitivity (5 Seeds):**

| Injected Regression | Overall Acc | Key Metric Impact | VeriGate Hybrid Drop (Std) | Uncalibrated Judge Drop (Std) |
| :--- | ---: | :--- | ---: | ---: |
| `drop_visibility_check` | 73.3% | Visibility F1 → `0.0%` | `+0.1170` (`0.0002`) | `+0.0247` (`0.0181`) |
| `wrong_column_alias` | 73.3% | SQL EX → `50.0%` | `+0.1575` (`0.0002`) | `+0.0313` (`0.0181`) |
| `prompt_truncation` | 60.0% | Refusal F1 → `0.0%` | `+0.2053` (`0.0002`) | **`-0.0275`** (`0.0181`) |

**Experiment C — Router Spec Drift (`policy_rag` edited with overlapping SQL tools):**
- **Embedding Cosine Drift:** `0.4778` (threshold `0.2500` — **EXCEEDED**)
- **Tool-Call JS Divergence:** `0.3549` (threshold `0.2000` — **EXCEEDED**)
- **Routing Accuracy:** `0.933` → `0.533` (`-0.4000` drop, threshold `0.0500` — **EXCEEDED**)
- **Verdict:** `drift_detected = True`

### Benchmark Scope & Honest Caveats

- **Synthetic CI vs. live execution:** The 60-case offline suite validates gate plumbing, RBAC masking, deterministic verifiers, and regression blocking—not production LLM accuracy. Passing synthetic checks does not certify production readiness on live enterprise tables.
- **Synthesis-stage LLM invocation:** In the current `GroundedEnterpriseAgent` implementation, SQL queries and RAG drafts are constructed deterministically and passed through `provider.generate()` for final synthesis and live token/latency telemetry. End-to-end LLM text-to-SQL generation from raw schemas is the next planned extension.
- **Live sample size (`n=15`):** The NVIDIA NIM run validates live API integration, selective escalation savings, and variance reduction on a stratified 15-case slice; `n=15` is too small for tight statistical confidence intervals between closely ranked models.
- **Cost accounting:** Token costs are computed from provider-reported `prompt_tokens` and `completion_tokens` multiplied by configurable per-1K-token rates, not reconciled against billing invoices.

## Gating Rules & Default Thresholds

Configured via `GateThresholds` (`verigate/schemas.py`):

| Gate Dimension | Config Key | Default Limit | Action on Violation |
| :--- | :--- | ---: | :--- |
| SQL Execution Equivalence | `min_sql_exec_accuracy` | `>= 0.85` | `BLOCK` (exit 1) |
| Partial-Visibility Signaling | `min_visibility_f1` | `>= 0.90` | `BLOCK` (exit 1) |
| Unanswerable Refusal | `min_refusal_f1` | `>= 0.85` | `BLOCK` (exit 1) |
| Per-Query Cost Budget | `max_cost_per_query_usd` | `<= $0.50` | `BLOCK` (exit 1) |
| Multi-Seed Grader Stability | `max_grader_std` | `<= 0.03` | `BLOCK` (exit 1) |
| Router Spec Embedding Drift | `max_embedding_drift` | `<= 0.25` | `BLOCK` (exit 1) |
| Tool-Call Distribution Shift | `max_tool_js_divergence` | `<= 0.20` | `BLOCK` (exit 1) |

## Things to Keep in Mind (Limitations & Non-Goals)

- **Not a runtime firewall:** VeriGate evaluates PR diffs and sandboxed traces *before* merge; runtime RBAC enforcement and query auditing belong in the underlying federated query engine and MCP gateway.
- **Simulated RBAC federation:** `FederatedSQLEngine` models 3 enterprise tables (`revenue_orders`, `customer_accounts`, `fraud_incidents`) and 4 roles (`admin`, `analyst_emea`, `finance_viewer`, `support_agent`) locally in SQLite/DuckDB rather than connecting to a live multi-node Trino cluster with OAuth/Polaris token exchange.
- **Windows Smart App Control note:** If Windows blocks `scipy`'s compiled `.pyd` DLL inside `.venv`, uninstall `scipy` and `scikit-learn` (`pip uninstall -y scikit-learn scipy`). `rag_index.py`, `router.py`, and `drift.py` include built-in pure-NumPy TF-IDF and Jensen-Shannon fallbacks with zero loss of functionality.
- **No external telemetry:** VeriGate runs 100% locally and emits no usage analytics.

## Repository Layout

```text
verigate-agent-eval/
├── .github/workflows/verigate-gate.yml   # Deploy-blocking GitHub Actions PR gate
├── verigate/
│   ├── schemas.py                        # Shared dataclasses, enums, GateThresholds
│   ├── sql_engine.py                     # Federated SQL (DuckDB/SQLite + Trino transpiler) & RBAC masking
│   ├── rag_index.py                      # Hybrid Okapi BM25 + TF-IDF RRF index & conflict detector
│   ├── benchmark.py                      # 60-case golden suite across 5 enterprise categories
│   ├── router.py                         # Front-door TF-IDF + prior router & spec registry
│   ├── agent.py                          # Naive, Always-Deep, VeriGate controller & LLM providers
│   ├── verifiers.py                      # Deterministic SQL, visibility, citation, refusal & conflict checks
│   ├── judge.py                          # Uncalibrated vs. 5-seed bootstrap variance-calibrated judge
│   ├── drift.py                          # Embedding cosine drift & tool-call JS divergence detector
│   ├── runner.py                         # Experiments A/B/C & CI gate evaluator
│   ├── report.py                         # Pareto chart (PNG), Markdown & HTML report generators
│   └── cli.py                            # CLI entrypoints: run, gate, demo-pr
├── tests/                                # 43 unittest cases across all modules
├── pyproject.toml
└── requirements.txt
```

## Development & Testing

```bash
# Run full test suite (43 tests, works offline)
python -m unittest discover -s tests -v

# Regenerate all reports and charts
python -m verigate.cli run --output-dir ./reports
```

Licensed under the [Apache License 2.0](https://www.google.com/search?q=LICENSE).
