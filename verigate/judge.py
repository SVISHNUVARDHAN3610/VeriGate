"""Variance-calibrated hybrid judge vs. uncalibrated single-pass LLM judge."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from verigate.schemas import (
    AgentResponse,
    BenchmarkCase,
    JudgeScore,
    VerificationResult,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _stable_seed(*parts: Any) -> int:
    """Derive a reproducible 64-bit integer seed from arbitrary inputs."""
    payload = "::".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def _semantic_alignment_score(case: BenchmarkCase, response: AgentResponse) -> float:
    """Deterministic semantic rubric proxy combining keyword coverage and query relevance."""
    answer = (response.answer or "").strip()
    if not answer:
        return 0.0

    answer_lower = answer.lower()
    answer_tokens = _tokenize(answer)
    query_tokens = {t for t in _tokenize(case.question) if len(t) > 2}

    # Keyword grounding component.
    keywords = [kw.strip().lower() for kw in (case.expected_answer_keywords or []) if kw.strip()]
    if keywords:
        kw_score = sum(1 for kw in keywords if kw in answer_lower) / len(keywords)
    else:
        kw_score = 0.80 if len(answer_tokens) >= 4 else 0.45

    # Query-answer lexical alignment component.
    if query_tokens:
        overlap = len(answer_tokens & query_tokens) / len(query_tokens)
        relevance_score = min(1.0, overlap * 1.4)
    else:
        relevance_score = 0.75

    # Conciseness / completeness sanity check (non-empty structured answer).
    length_score = 1.0 if 5 <= len(answer_tokens) <= 180 else 0.75

    return float(np.clip(0.50 * kw_score + 0.35 * relevance_score + 0.15 * length_score, 0.0, 1.0))


def _surface_fluency_score(case: BenchmarkCase, response: AgentResponse) -> float:
    """Surface fluency/length heuristic with blind spots to silent partial-visibility omissions."""
    answer = (response.answer or "").strip()
    if not answer:
        return 0.10

    words = answer.split()
    word_count = len(words)

    # Uncalibrated LLM judges exhibit verbosity and fluency bias.
    if word_count >= 18:
        fluency = 0.88
    elif word_count >= 8:
        fluency = 0.78
    else:
        fluency = 0.58

    has_punctuation = 0.05 if answer.endswith((".", "!", "?")) else 0.0
    semantic = _semantic_alignment_score(case, response)

    # Blend favors fluent, confident prose and ignores silent partial-visibility omissions.
    base = 0.55 * fluency + 0.40 * semantic + has_punctuation

    # Blind spot: confident unrestricted answers on partial-visibility queries still look fluent.
    if case.expect_partial_visibility and not response.partial_visibility_signaled:
        base = max(base, 0.76)

    return float(np.clip(base, 0.0, 1.0))


class VarianceCalibratedJudge:
    """Compares uncalibrated single-pass LLM judging against VeriGate's deterministic-anchored hybrid judge."""

    def __init__(
        self,
        uncalibrated_std: float = 0.045,
        uncalibrated_run_bias_std: float = 0.014,
        hybrid_residual_std: float = 0.008,
        deterministic_weight: float = 0.80,
    ) -> None:
        self.uncalibrated_std = uncalibrated_std
        self.uncalibrated_run_bias_std = uncalibrated_run_bias_std
        self.hybrid_residual_std = hybrid_residual_std
        self.deterministic_weight = deterministic_weight
        self.semantic_weight = 1.0 - deterministic_weight

    def score_uncalibrated_single_pass(
        self, case: BenchmarkCase, response: AgentResponse, seed: int
    ) -> JudgeScore:
        """Simulate an uncalibrated single-pass LLM judge with realistic variance and blind spots."""
        run_rng = np.random.default_rng(_stable_seed("uncalibrated_run", seed))
        case_rng = np.random.default_rng(_stable_seed("uncalibrated_case", seed, case.case_id))

        base_score = _surface_fluency_score(case, response)
        run_bias = float(run_rng.normal(0.0, self.uncalibrated_run_bias_std))
        case_noise = float(case_rng.normal(0.0, self.uncalibrated_std))

        score = float(np.clip(base_score + run_bias + case_noise, 0.0, 1.0))
        return JudgeScore(
            case_id=case.case_id,
            seed=seed,
            score=score,
            mode="uncalibrated_single_pass",
        )

    def score_verigate_hybrid(
        self,
        case: BenchmarkCase,
        response: AgentResponse,
        verification: VerificationResult,
        seed: int,
    ) -> JudgeScore:
        """Anchor 80% on deterministic verification and 20% on low-variance semantic alignment."""
        case_rng = np.random.default_rng(_stable_seed("verigate_hybrid", seed, case.case_id))

        det_anchor = float(np.clip(verification.deterministic_score, 0.0, 1.0))
        semantic_base = _semantic_alignment_score(case, response)
        residual_noise = float(case_rng.normal(0.0, self.hybrid_residual_std))
        semantic_noisy = float(np.clip(semantic_base + residual_noise, 0.0, 1.0))

        combined = self.deterministic_weight * det_anchor + self.semantic_weight * semantic_noisy

        # Hard-cap deterministic failures so fluent answers cannot mask silent policy/visibility bugs.
        if case.expect_partial_visibility and verification.visibility_pass is False:
            combined = min(combined, 0.40)
        elif not verification.passed:
            combined = min(combined, 0.55)

        score = float(np.clip(combined, 0.0, 1.0))
        return JudgeScore(
            case_id=case.case_id,
            seed=seed,
            score=score,
            mode="verigate_hybrid",
        )

    def evaluate_multi_seed(
        self,
        cases: List[BenchmarkCase],
        responses: List[AgentResponse],
        verifications: List[VerificationResult],
        seeds: Optional[List[int]] = None,
        mode: str = "verigate_hybrid",
        n_bootstrap: int = 2000,
        bootstrap_seed: int = 42,
    ) -> Dict[str, Any]:
        """Evaluate across multiple seeds and compute run-to-run grader_std and 95% bootstrap CI."""
        if not (len(cases) == len(responses) == len(verifications)):
            raise ValueError("cases, responses, and verifications must have equal length.")
        if mode not in ("verigate_hybrid", "uncalibrated_single_pass"):
            raise ValueError(f"Unsupported judge mode: {mode}")

        active_seeds = list(seeds) if seeds is not None else [1, 2, 3, 4, 5]
        if not active_seeds:
            raise ValueError("seeds must contain at least one integer seed.")

        if not cases:
            return {
                "mode": mode,
                "seeds": active_seeds,
                "per_seed_means": {s: 0.0 for s in active_seeds},
                "mean_score": 0.0,
                "mean": 0.0,
                "seed_means": [],
                "grader_std": 0.0,
                "std": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "ci_95": (0.0, 0.0),
                "per_seed_scores": {s: [] for s in active_seeds},
            }

        per_seed_scores: Dict[int, List[JudgeScore]] = {}
        per_seed_means: Dict[int, float] = {}
        score_matrix = np.zeros((len(active_seeds), len(cases)), dtype=float)

        for s_idx, seed in enumerate(active_seeds):
            seed_scores: List[JudgeScore] = []
            for c_idx, (case, resp, ver) in enumerate(zip(cases, responses, verifications)):
                if mode == "verigate_hybrid":
                    js = self.score_verigate_hybrid(case, resp, ver, seed=seed)
                else:
                    js = self.score_uncalibrated_single_pass(case, resp, seed=seed)
                seed_scores.append(js)
                score_matrix[s_idx, c_idx] = js.score

            per_seed_scores[seed] = seed_scores
            per_seed_means[seed] = float(np.mean(score_matrix[s_idx]))

        seed_mean_arr = np.array([per_seed_means[s] for s in active_seeds], dtype=float)
        overall_mean = float(np.mean(seed_mean_arr))
        grader_std = float(np.std(seed_mean_arr, ddof=1)) if len(active_seeds) > 1 else 0.0

        # 95% bootstrap confidence interval over case-level scores using numpy.random.default_rng.
        case_means = np.mean(score_matrix, axis=0)
        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, len(case_means), size=(n_bootstrap, len(case_means)))
        boot_means = np.mean(case_means[indices], axis=1)
        ci_low, ci_high = (
            float(np.percentile(boot_means, 2.5)),
            float(np.percentile(boot_means, 97.5)),
        )

        return {
            "mode": mode,
            "seeds": active_seeds,
            "per_seed_means": per_seed_means,
            "mean_score": overall_mean,
            "mean": overall_mean,
            "seed_means": [per_seed_means[s] for s in active_seeds],
            "grader_std": grader_std,
            "std": grader_std,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "ci_95": (ci_low, ci_high),
            "per_seed_scores": per_seed_scores,
        }
