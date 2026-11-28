"""Front-door query router with TF-IDF cosine similarity, domain priors, and spec drift tracking."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer as _SklearnTfidfVectorizer

    _HAS_SKLEARN = True
except ImportError:  # pragma: no cover - fallback when scikit-learn is absent
    _SklearnTfidfVectorizer = None
    _HAS_SKLEARN = False


_TOKEN_RE = re.compile(r"[a-z0-9_]+")

# Shared anchor corpus keeps the TF-IDF vocabulary rich and dimensionally stable
# across spec updates so cosine drift measurements compare aligned vectors.
_SHARED_DOMAIN_ANCHORS: Tuple[str, ...] = (
    "sql query database table schema revenue arr bookings sales pipeline quarter quarterly "
    "region account accounts customer customers transaction transactions fraud alert alerts "
    "amount balance count sum average avg total group by top rank metric metrics analytics "
    "invoice billing churn cohort retention rate margin profit loss warehouse federated",
    "policy policies compliance corporate handbook guidelines procedure procedures sla "
    "security gdpr soc2 hipaa iso retention deletion privacy pii encryption access control "
    "pto vacation leave expense reimbursement travel contractor vendor procurement refund "
    "approval exception legal audit governance document documents handbook manual rule rules",
    "enterprise assistant general support operations finance engineering hr escalation "
    "review verification report summary analysis conflict refusal visibility permissions",
)

_SQL_KEYWORD_PRIORS: Dict[str, float] = {
    "sql": 1.4,
    "revenue": 1.3,
    "arr": 1.3,
    "mrr": 1.2,
    "bookings": 1.2,
    "sales": 1.1,
    "quarter": 1.0,
    "quarterly": 1.0,
    "q1": 1.0,
    "q2": 1.0,
    "q3": 1.0,
    "q4": 1.0,
    "region": 0.9,
    "account": 0.9,
    "accounts": 1.0,
    "customer": 0.7,
    "customers": 0.8,
    "transaction": 1.1,
    "transactions": 1.2,
    "fraud": 1.3,
    "flagged": 1.0,
    "total": 0.9,
    "sum": 1.1,
    "average": 1.0,
    "avg": 1.1,
    "count": 1.1,
    "top": 0.7,
    "table": 1.0,
    "column": 1.0,
    "balance": 1.0,
    "amount": 0.8,
    "churn": 1.0,
    "margin": 1.0,
    "pipeline": 0.9,
    "invoice": 0.8,
    "invoices": 0.9,
    "breakdown": 0.9,
    "metrics": 0.9,
    "analytics": 1.0,
}

_RAG_KEYWORD_PRIORS: Dict[str, float] = {
    "policy": 1.5,
    "policies": 1.5,
    "compliance": 1.4,
    "guideline": 1.2,
    "guidelines": 1.2,
    "procedure": 1.1,
    "procedures": 1.1,
    "handbook": 1.3,
    "gdpr": 1.4,
    "soc2": 1.4,
    "hipaa": 1.3,
    "sla": 1.2,
    "retention": 1.1,
    "privacy": 1.2,
    "security": 1.1,
    "pto": 1.3,
    "vacation": 1.2,
    "reimbursement": 1.3,
    "expense": 1.2,
    "expenses": 1.2,
    "refund": 1.1,
    "contractor": 1.1,
    "contractors": 1.1,
    "approval": 1.0,
    "exception": 1.0,
    "legal": 1.1,
    "governance": 1.1,
    "audit": 0.9,
    "allowed": 0.9,
    "permitted": 1.0,
    "prohibited": 1.1,
    "encryption": 1.1,
    "incident": 1.0,
    "escalation": 0.9,
    "document": 1.0,
    "documents": 1.0,
    "rule": 1.0,
    "rules": 1.0,
    "official": 1.2,
    "officially": 1.2,
    "defined": 1.3,
    "definition": 1.4,
    "classify": 1.2,
    "bidding": 1.3,
    "vendor": 1.2,
    "quotes": 1.2,
    "discount": 1.1,
    "approve": 1.2,
    "wire": 1.2,
    "transfers": 1.1,
    "verification": 1.1,
    "required": 1.0,
    "dress": 1.3,
    "code": 1.1,
    "limit": 1.1,
    "lockers": 1.2,
    "eligible": 1.2,
    "window": 1.1,
    "recognition": 1.3,
    "policy_version": 1.2,
    "should": 0.9,
    "who": 0.8,
    "when": 0.8,
    "can": 0.7,
    "according": 1.3,
    "addendum": 1.3,
    "conflict": 1.4,
    "conflicting": 1.4,
    "uptime": 1.3,
    "credit": 1.2,
    "credits": 1.2,
    "breach": 1.2,
    "threshold": 1.1,
    "recognized": 1.3,
    "recognize": 1.3,
    "claim": 1.1,
    "claims": 1.1,
    "days": 1.0,
}


def _tokenize_ngrams(text: str) -> List[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


class _NumpyTfidfVectorizer:
    """Deterministic L2-normalized unigram+bigram TF-IDF vectorizer (NumPy fallback)."""

    def __init__(self) -> None:
        self.vocabulary_: Dict[str, int] = {}
        self.idf_: np.ndarray = np.array([], dtype=np.float64)

    def fit(self, documents: Iterable[str]) -> "_NumpyTfidfVectorizer":
        docs = list(documents)
        n_docs = len(docs)
        df: Counter[str] = Counter()
        for doc in docs:
            for term in set(_tokenize_ngrams(doc)):
                df[term] += 1

        sorted_terms = sorted(df.keys())
        self.vocabulary_ = {term: idx for idx, term in enumerate(sorted_terms)}
        # Smooth IDF matching sklearn's default smooth_idf=True: log((1 + n) / (1 + df)) + 1
        self.idf_ = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0 for t in sorted_terms],
            dtype=np.float64,
        )
        return self

    def transform(self, documents: Iterable[str]) -> np.ndarray:
        docs = list(documents)
        mat = np.zeros((len(docs), len(self.vocabulary_)), dtype=np.float64)
        for row_idx, doc in enumerate(docs):
            counts = Counter(_tokenize_ngrams(doc))
            for term, tf in counts.items():
                col_idx = self.vocabulary_.get(term)
                if col_idx is not None:
                    mat[row_idx, col_idx] = (1.0 + math.log(tf)) * self.idf_[col_idx]
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 0.0:
                mat[row_idx] /= norm
        return mat

    def fit_transform(self, documents: Iterable[str]) -> np.ndarray:
        docs = list(documents)
        self.fit(docs)
        return self.transform(docs)


@dataclass
class AgentSpec:
    """Registered downstream specialist specification for the front-door router."""

    name: str
    description: str
    allowed_tools: List[str] = field(default_factory=list)
    prompt_version: str = "v1.0"


def default_agent_specs() -> List[AgentSpec]:
    """Return the default enterprise SQL analyst and policy RAG agent specs."""
    return [
        AgentSpec(
            name="sql_analyst",
            description=(
                "Structured enterprise SQL analytics agent for revenue, ARR, bookings, "
                "regional sales, customer accounts, transaction totals, churn metrics, "
                "billing invoices, and fraud detection queries over federated database tables."
            ),
            allowed_tools=["sql_query", "schema_inspect"],
            prompt_version="v1.0",
        ),
        AgentSpec(
            name="policy_rag",
            description=(
                "Unstructured corporate policy and compliance retrieval agent for employee "
                "handbooks, data retention rules, GDPR, SOC2, security procedures, SLA terms, "
                "PTO, expense reimbursement, refund policies, and legal governance documents."
            ),
            allowed_tools=["rag_search", "conflict_check"],
            prompt_version="v1.0",
        ),
    ]


class FrontDoorRouter:
    """Deterministic TF-IDF + domain-prior front-door router for enterprise agents."""

    def __init__(
        self,
        specs: Optional[List[AgentSpec]] = None,
        tfidf_weight: float = 0.65,
        prior_weight: float = 0.35,
    ) -> None:
        self.tfidf_weight = tfidf_weight
        self.prior_weight = prior_weight
        self._specs: Dict[str, AgentSpec] = {}
        for spec in specs if specs is not None else default_agent_specs():
            self._specs[spec.name] = AgentSpec(
                name=spec.name,
                description=spec.description,
                allowed_tools=list(spec.allowed_tools),
                prompt_version=spec.prompt_version,
            )

        self._vectorizer = self._create_vectorizer()
        self._fit_shared_vocabulary()
        self._spec_vectors: Dict[str, np.ndarray] = {}
        self._refresh_spec_vectors()

    @staticmethod
    def _create_vectorizer():
        if _HAS_SKLEARN and _SklearnTfidfVectorizer is not None:
            return _SklearnTfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=True,
                norm="l2",
                token_pattern=r"[a-zA-Z0-9_]+",
            )
        return _NumpyTfidfVectorizer()

    def _spec_document(self, spec: AgentSpec) -> str:
        tools_text = " ".join(spec.allowed_tools)
        return f"{spec.name} {spec.description} {tools_text}".strip()

    def _fit_shared_vocabulary(self) -> None:
        corpus = [self._spec_document(self._specs[name]) for name in sorted(self._specs)]
        corpus.extend(_SHARED_DOMAIN_ANCHORS)
        self._vectorizer.fit(corpus)

    def _transform_dense(self, texts: List[str]) -> np.ndarray:
        mat = self._vectorizer.transform(texts)
        if hasattr(mat, "toarray"):
            arr = mat.toarray().astype(np.float64)
        else:
            arr = np.asarray(mat, dtype=np.float64)
        return arr

    def _refresh_spec_vectors(self) -> None:
        names = sorted(self._specs.keys())
        docs = [self._spec_document(self._specs[name]) for name in names]
        matrix = self._transform_dense(docs)
        self._spec_vectors = {name: matrix[i].copy() for i, name in enumerate(names)}

    @property
    def specs(self) -> Dict[str, AgentSpec]:
        """Return a shallow mapping of registered AgentSpec objects."""
        return dict(self._specs)

    def get_spec(self, agent_name: str) -> AgentSpec:
        if agent_name not in self._specs:
            raise KeyError(f"Unknown agent spec: {agent_name!r}")
        return self._specs[agent_name]

    def update_spec(
        self,
        agent_name: str,
        new_description: str,
        new_tools: Optional[List[str]] = None,
    ) -> AgentSpec:
        """Update an agent's description and/or allowed tools and refresh embeddings."""
        if agent_name not in self._specs:
            raise KeyError(f"Unknown agent spec: {agent_name!r}")
        spec = self._specs[agent_name]
        spec.description = new_description
        if new_tools is not None:
            spec.allowed_tools = list(new_tools)
        self._refresh_spec_vectors()
        return spec

    def get_spec_embeddings(self) -> Dict[str, np.ndarray]:
        """Return deterministic L2-normalized TF-IDF vectors over the shared vocabulary."""
        return {name: vec.copy() for name, vec in self._spec_vectors.items()}

    @staticmethod
    def _spec_to_route_label(spec: AgentSpec) -> str:
        lower_name = spec.name.lower()
        lower_tools = " ".join(spec.allowed_tools).lower()
        if "sql" in lower_name or "sql" in lower_tools:
            return "sql"
        if "rag" in lower_name or "policy" in lower_name or "rag" in lower_tools:
            return "rag"
        return spec.name

    @staticmethod
    def _domain_priors(query: str) -> Dict[str, float]:
        tokens = _TOKEN_RE.findall(query.lower())
        sql_raw = sum(_SQL_KEYWORD_PRIORS.get(tok, 0.0) for tok in tokens)
        rag_raw = sum(_RAG_KEYWORD_PRIORS.get(tok, 0.0) for tok in tokens)
        # Smooth saturation into [0, 1]
        sql_score = 1.0 - math.exp(-0.45 * sql_raw)
        rag_score = 1.0 - math.exp(-0.45 * rag_raw)
        return {"sql": sql_score, "rag": rag_score}

    def route(self, query: str) -> Tuple[str, float, Dict[str, float]]:
        """Route a query to 'sql' or 'rag' and return (routed_tool, confidence, scores)."""
        q_vec = self._transform_dense([query])[0]
        priors = self._domain_priors(query)

        # Compute per-route similarity taking the max across specs mapping to that route.
        route_tfidf: Dict[str, float] = {}
        route_spec_overlap: Dict[str, float] = {}
        for name, spec in self._specs.items():
            route_label = self._spec_to_route_label(spec)
            sim = float(np.dot(q_vec, self._spec_vectors[name]))
            sim = max(0.0, min(1.0, sim))
            if route_label not in route_tfidf or sim > route_tfidf[route_label]:
                route_tfidf[route_label] = sim
            # Also track whether the spec's own description/tools drifted toward another domain.
            spec_priors = self._domain_priors(self._spec_document(spec))
            route_spec_overlap[route_label] = max(
                route_spec_overlap.get(route_label, 0.0),
                spec_priors.get(route_label, 0.0),
            )

        scores: Dict[str, float] = {}
        for route_label, tfidf_sim in route_tfidf.items():
            prior_val = priors.get(route_label, 0.0)
            # Modulate prior slightly by spec alignment so spec drift visibly affects routing.
            alignment = 0.5 + 0.5 * route_spec_overlap.get(route_label, 0.5)
            combined = self.tfidf_weight * tfidf_sim + self.prior_weight * prior_val * alignment
            scores[route_label] = round(float(combined), 6)

        if not scores:
            return "rag", 0.5, {"sql": 0.0, "rag": 0.0}

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        best_tool, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0

        margin = max(0.0, best_score - second_score)
        total = best_score + second_score
        # Convert margin and signal strength into a calibrated confidence in [0.50, 0.99].
        if total <= 1e-9:
            confidence = 0.50
        else:
            rel_margin = margin / (total + 0.15)
            signal_boost = min(0.25, best_score * 0.45)
            confidence = 0.50 + 0.48 * rel_margin + signal_boost
            confidence = max(0.50, min(0.99, confidence))

        return best_tool, round(float(confidence), 4), scores
