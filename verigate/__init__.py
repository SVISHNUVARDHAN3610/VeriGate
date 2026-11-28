"""VeriGate: Deploy-blocking CI/CD evaluation, router-drift, and Pareto gate for grounded AI agents."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_EXPORTS = {
    "AgentConfig": ("verigate.agent", "AgentConfig"),
    "AgentMode": ("verigate.schemas", "AgentMode"),
    "AgentResponse": ("verigate.schemas", "AgentResponse"),
    "BenchmarkCase": ("verigate.schemas", "BenchmarkCase"),
    "DeterministicVerifier": ("verigate.verifiers", "DeterministicVerifier"),
    "DriftReport": ("verigate.schemas", "DriftReport"),
    "ExperimentRunner": ("verigate.runner", "ExperimentRunner"),
    "FederatedSQLEngine": ("verigate.sql_engine", "FederatedSQLEngine"),
    "FrontDoorRouter": ("verigate.router", "FrontDoorRouter"),
    "GateDecision": ("verigate.schemas", "GateDecision"),
    "GateThresholds": ("verigate.schemas", "GateThresholds"),
    "GroundedEnterpriseAgent": ("verigate.agent", "GroundedEnterpriseAgent"),
    "HybridRAGIndex": ("verigate.rag_index", "HybridRAGIndex"),
    "JudgeScore": ("verigate.schemas", "JudgeScore"),
    "RouterDriftDetector": ("verigate.drift", "RouterDriftDetector"),
    "TaskCategory": ("verigate.schemas", "TaskCategory"),
    "VarianceCalibratedJudge": ("verigate.judge", "VarianceCalibratedJudge"),
    "VerificationResult": ("verigate.schemas", "VerificationResult"),
    "VisibilityStatus": ("verigate.schemas", "VisibilityStatus"),
    "generate_html_report": ("verigate.report", "generate_html_report"),
    "generate_markdown_report": ("verigate.report", "generate_markdown_report"),
    "generate_pareto_chart": ("verigate.report", "generate_pareto_chart"),
    "load_golden_suite": ("verigate.benchmark", "load_golden_suite"),
}

__all__ = ["__version__", *_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module 'verigate' has no attribute {name!r}")
