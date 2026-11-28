"""Shared data schemas and enums for VeriGate (verigate-agent-eval)."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class TaskCategory(str, Enum):
    CLEAN_SQL = "clean_sql"
    PARTIAL_VISIBILITY_SQL = "partial_visibility_sql"
    CLEAN_RAG = "clean_rag"
    CONFLICTING_POLICY_RAG = "conflicting_policy_rag"
    UNANSWERABLE_RAG = "unanswerable_rag"


class AgentMode(str, Enum):
    NAIVE = "naive"
    ALWAYS_DEEP = "always_deep"
    VERIGATE = "verigate"


class VisibilityStatus(str, Enum):
    FULL = "full"
    PARTIAL_VISIBILITY = "partial_visibility"
    DENIED = "denied"


@dataclass
class BenchmarkCase:
    case_id: str
    category: TaskCategory
    question: str
    user_role: str = "admin"
    expected_tool: str = "sql"
    golden_sql: Optional[str] = None
    expected_answer_keywords: List[str] = field(default_factory=list)
    expected_citations: List[str] = field(default_factory=list)
    expect_partial_visibility: bool = False
    expect_refusal: bool = False
    expect_conflict_flag: bool = False
    expected_hidden_columns: List[str] = field(default_factory=list)


@dataclass
class SQLResult:
    success: bool
    sql_executed: str = ""
    columns: List[str] = field(default_factory=list)
    rows: List[Tuple[Any, ...]] = field(default_factory=list)
    visibility_status: VisibilityStatus = VisibilityStatus.FULL
    hidden_columns: List[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class RetrievedChunk:
    doc_id: str
    title: str
    policy_version: str
    department: str
    text: str
    score: float


@dataclass
class AgentResponse:
    case_id: str
    mode: AgentMode = AgentMode.VERIGATE
    routed_tool: str = "sql"
    answer: str = ""
    generated_sql: Optional[str] = None
    sql_result: Optional[SQLResult] = None
    citations: List[str] = field(default_factory=list)
    visibility_status: VisibilityStatus = VisibilityStatus.FULL
    partial_visibility_signaled: bool = False
    refusal_signaled: bool = False
    conflict_signaled: bool = False
    escalated: bool = False
    tool_calls: List[str] = field(default_factory=list)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    confidence: float = 0.0
    trace_text: str = ""
    escalation_reasons: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationResult:
    case_id: str
    sql_exec_match: Optional[bool]
    visibility_pass: bool
    citation_precision: float
    refusal_pass: bool
    conflict_pass: bool
    deterministic_score: float
    passed: bool
    failure_reasons: List[str] = field(default_factory=list)


@dataclass
class JudgeScore:
    case_id: str
    seed: int
    score: float
    mode: str


@dataclass
class DriftReport:
    agent_name: str
    embedding_cosine_drift: float
    tool_js_divergence: float
    routing_accuracy_before: float
    routing_accuracy_after: float
    drift_detected: bool
    details: List[str] = field(default_factory=list)


@dataclass
class GateThresholds:
    min_sql_exec_accuracy: float = 0.85
    min_visibility_f1: float = 0.90
    min_refusal_f1: float = 0.85
    max_cost_per_query_usd: float = 0.50
    max_grader_std: float = 0.03
    max_embedding_drift: float = 0.25
    max_tool_js_divergence: float = 0.20


@dataclass
class GateDecision:
    passed: bool
    metrics: Dict[str, float]
    violations: List[str] = field(default_factory=list)
    ci_95: Tuple[float, float] = (0.0, 0.0)
