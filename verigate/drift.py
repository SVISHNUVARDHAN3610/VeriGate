"""Router-drift detection via TF-IDF cosine distance and tool-call Jensen-Shannon divergence."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.spatial.distance import jensenshannon

from verigate.schemas import (
    AgentResponse,
    BenchmarkCase,
    DriftReport,
    GateThresholds,
)

try:
    from sklearn.feature_extraction.text import TfidfVectorizer as _SklearnTfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as _sklearn_cosine_similarity

    _HAS_SKLEARN = True
except ImportError:  # pragma: no cover - fallback when scikit-learn is unavailable
    _SklearnTfidfVectorizer = None
    _sklearn_cosine_similarity = None
    _HAS_SKLEARN = False

_LAPLACE_SMOOTHING = 1e-9
_WORD_RE = re.compile(r"(?u)\b\w\w+\b")


def _extract_word_and_char_ngrams(text: str) -> List[str]:
    """Extract combined word unigrams/bigrams and character n-grams for pure-numpy TF-IDF fallback."""
    lower = (text or "").lower().strip()
    if not lower:
        return []
    words = _WORD_RE.findall(lower)
    tokens: List[str] = [f"w:{w}" for w in words]
    for i in range(len(words) - 1):
        tokens.append(f"w2:{words[i]}_{words[i + 1]}")
    for w in words:
        padded = f" {w} "
        for n in (3, 4):
            if len(padded) >= n:
                for idx in range(len(padded) - n + 1):
                    tokens.append(f"c{n}:{padded[idx : idx + n]}")
    return tokens


def _numpy_tfidf_matrix(corpus: Sequence[str]) -> np.ndarray:
    """Compute L2-normalized TF-IDF matrix with smooth IDF matching scikit-learn defaults."""
    doc_tokens = [_extract_word_and_char_ngrams(doc) for doc in corpus]
    vocab: Dict[str, int] = {}
    df: Counter[str] = Counter()

    for tokens in doc_tokens:
        for tok in set(tokens):
            df[tok] += 1
            if tok not in vocab:
                vocab[tok] = len(vocab)

    n_docs = len(corpus)
    n_terms = len(vocab)
    if n_terms == 0:
        return np.zeros((n_docs, 1), dtype=float)

    idf = np.zeros(n_terms, dtype=float)
    for tok, col_idx in vocab.items():
        idf[col_idx] = math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0

    mat = np.zeros((n_docs, n_terms), dtype=float)
    for row_idx, tokens in enumerate(doc_tokens):
        counts = Counter(tokens)
        for tok, cnt in counts.items():
            mat[row_idx, vocab[tok]] = float(cnt) * idf[vocab[tok]]
        norm = float(np.linalg.norm(mat[row_idx]))
        if norm > 0.0:
            mat[row_idx] /= norm

    return mat


def _extract_tool_calls(responses: Sequence[AgentResponse]) -> List[str]:
    """Extract observed tool/route labels from a list of AgentResponse objects."""
    tools: List[str] = []
    for resp in responses:
        if resp.tool_calls:
            tools.extend([t for t in resp.tool_calls if t])
        elif resp.routed_tool:
            tools.append(resp.routed_tool)
    return tools


def _compute_routing_accuracy(
    cases: Sequence[BenchmarkCase], responses: Sequence[AgentResponse]
) -> float:
    """Compute fraction of cases routed to the expected agent."""
    evaluated = 0
    correct = 0
    for case, resp in zip(cases, responses):
        expected = case.expected_tool
        if not expected:
            continue
        evaluated += 1
        expected_norm = str(expected).strip().lower()
        routed = (resp.routed_tool or "").strip().lower()
        if routed and routed == expected_norm:
            correct += 1
        elif not routed and any(
            str(t).strip().lower() == expected_norm for t in (resp.tool_calls or [])
        ):
            correct += 1
    return (correct / evaluated) if evaluated > 0 else 1.0


class RouterDriftDetector:
    """Detects router prompt/description drift and tool-call distribution shifts."""

    def compute_embedding_drift(
        self,
        baseline_descriptions: Dict[str, str],
        candidate_descriptions: Dict[str, str],
    ) -> float:
        """Compute mean TF-IDF cosine distance in [0.0, 1.0] across baseline & candidate descriptions."""
        agent_keys = sorted(set(baseline_descriptions.keys()) | set(candidate_descriptions.keys()))
        if not agent_keys:
            return 0.0

        base_texts = [baseline_descriptions.get(k, "") or "" for k in agent_keys]
        cand_texts = [candidate_descriptions.get(k, "") or "" for k in agent_keys]
        corpus = base_texts + cand_texts

        if not any(t.strip() for t in corpus):
            return 0.0

        n = len(agent_keys)
        if _HAS_SKLEARN and _SklearnTfidfVectorizer is not None and _sklearn_cosine_similarity is not None:
            vectorizer = _SklearnTfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
            )
            try:
                tfidf_char = vectorizer.fit_transform(corpus)
                word_vec = _SklearnTfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                )
                tfidf_word = word_vec.fit_transform(corpus)
                distances: List[float] = []
                for idx in range(n):
                    if not base_texts[idx].strip() and not cand_texts[idx].strip():
                        distances.append(0.0)
                        continue
                    if not base_texts[idx].strip() or not cand_texts[idx].strip():
                        distances.append(1.0)
                        continue
                    sim_char = float(_sklearn_cosine_similarity(tfidf_char[idx], tfidf_char[n + idx])[0, 0])
                    sim_word = float(_sklearn_cosine_similarity(tfidf_word[idx], tfidf_word[n + idx])[0, 0])
                    sim = 0.5 * sim_char + 0.5 * sim_word
                    distances.append(float(np.clip(1.0 - sim, 0.0, 1.0)))
                return float(np.mean(distances))
            except ValueError:
                pass

        # Pure-numpy TF-IDF fallback (exact word + char n-gram cosine distance).
        mat = _numpy_tfidf_matrix(corpus)
        distances = []
        for idx in range(n):
            if not base_texts[idx].strip() and not cand_texts[idx].strip():
                distances.append(0.0)
                continue
            if not base_texts[idx].strip() or not cand_texts[idx].strip():
                distances.append(1.0)
                continue
            sim = float(np.dot(mat[idx], mat[n + idx]))
            distances.append(float(np.clip(1.0 - sim, 0.0, 1.0)))

        return float(np.mean(distances))

    def compute_tool_js_divergence(
        self,
        baseline_tool_calls: List[str],
        candidate_tool_calls: List[str],
    ) -> float:
        """Compute base-2 Jensen-Shannon divergence in [0.0, 1.0] over empirical tool distributions."""
        vocab = sorted(set(baseline_tool_calls) | set(candidate_tool_calls))
        if not vocab:
            return 0.0

        base_counts = Counter(baseline_tool_calls)
        cand_counts = Counter(candidate_tool_calls)

        p = np.array([base_counts.get(t, 0) + _LAPLACE_SMOOTHING for t in vocab], dtype=float)
        q = np.array([cand_counts.get(t, 0) + _LAPLACE_SMOOTHING for t in vocab], dtype=float)
        p /= p.sum()
        q /= q.sum()

        # scipy.spatial.distance.jensenshannon returns sqrt(JSD); square for exact base-2 JSD in [0, 1].
        js_dist = float(jensenshannon(p, q, base=2.0))
        if math.isnan(js_dist):
            return 0.0
        return float(np.clip(js_dist ** 2, 0.0, 1.0))

    def evaluate_drift(
        self,
        agent_name: str,
        baseline_descriptions: Dict[str, str],
        candidate_descriptions: Dict[str, str],
        baseline_responses: List[AgentResponse],
        candidate_responses: List[AgentResponse],
        cases: List[BenchmarkCase],
        thresholds: Optional[GateThresholds] = None,
    ) -> DriftReport:
        """Evaluate description drift, tool-call JS divergence, and routing accuracy delta."""
        active_thresholds = thresholds or GateThresholds()

        embedding_drift = self.compute_embedding_drift(
            baseline_descriptions, candidate_descriptions
        )
        baseline_tools = _extract_tool_calls(baseline_responses)
        candidate_tools = _extract_tool_calls(candidate_responses)
        tool_js = self.compute_tool_js_divergence(baseline_tools, candidate_tools)

        acc_before = _compute_routing_accuracy(cases, baseline_responses)
        acc_after = _compute_routing_accuracy(cases, candidate_responses)
        acc_drop = acc_before - acc_after

        max_emb = getattr(active_thresholds, "max_embedding_drift", 0.15)
        max_js = getattr(active_thresholds, "max_tool_js_divergence", 0.10)
        max_drop = getattr(active_thresholds, "max_routing_accuracy_drop", 0.05)

        details: List[str] = []
        if embedding_drift > max_emb:
            details.append(
                f"Embedding cosine drift {embedding_drift:.4f} exceeds threshold {max_emb:.4f}."
            )
        if tool_js > max_js:
            details.append(
                f"Tool-call JS divergence {tool_js:.4f} exceeds threshold {max_js:.4f}."
            )
        if acc_drop > max_drop:
            details.append(
                f"Routing accuracy dropped by {acc_drop:.4f} ({acc_before:.3f} -> {acc_after:.3f}), "
                f"exceeding threshold {max_drop:.4f}."
            )

        drift_detected = bool(details)
        if not details:
            details.append("No router drift detected within configured thresholds.")

        return DriftReport(
            agent_name=agent_name,
            embedding_cosine_drift=embedding_drift,
            tool_js_divergence=tool_js,
            routing_accuracy_before=acc_before,
            routing_accuracy_after=acc_after,
            drift_detected=drift_detected,
            details=details,
        )
