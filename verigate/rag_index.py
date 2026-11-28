"""Hybrid BM25 + TF-IDF dense RAG index with RRF fusion and policy conflict detection."""

import importlib.util
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from verigate.schemas import RetrievedChunk

_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "can", "could", "this", "that", "these", "those",
    "it", "its", "we", "our", "you", "your", "they", "their", "what", "which",
    "who", "how", "when", "where", "why", "all", "any", "not", "no", "into",
}

_CORPUS_DOCS: List[Dict[str, str]] = [
    # --- Clean Canonical Policies (26 documents) ---
    {
        "doc_id": "DOC-FIN-01",
        "title": "Enterprise Expense Reimbursement Policy",
        "policy_version": "v2026.1",
        "department": "Finance",
        "text": (
            "Employees traveling for business are reimbursed up to $75 per day for meals "
            "and actual economy airfare costs. Itemized receipts are mandatory for any single "
            "expense exceeding $25. Expense reports must be submitted in Concur within 14 days "
            "of trip completion for manager approval and payroll reimbursement."
        ),
    },
    {
        "doc_id": "DOC-FIN-02",
        "title": "Vendor Procurement and Purchase Order Thresholds",
        "policy_version": "v2026.1",
        "department": "Finance",
        "text": (
            "All external vendor purchases exceeding $10,000 require an approved Purchase Order "
            "prior to contract execution. Purchases above $50,000 require competitive bidding "
            "with at least three qualified vendor quotes. Contracts exceeding $100,000 require "
            "written sign-off from the VP of Finance."
        ),
    },
    {
        "doc_id": "DOC-FIN-03",
        "title": "Multi-Currency Invoice Settlement Policy",
        "policy_version": "v2025.3",
        "department": "Finance",
        "text": (
            "Enterprise invoices may be settled in USD, EUR, or GBP. Foreign currency conversions "
            "use the published ECB or Federal Reserve spot exchange rate on the invoice date. "
            "FX settlement variances exceeding 2.5% must be escalated to Corporate Treasury."
        ),
    },
    {
        "doc_id": "DOC-FIN-04",
        "title": "Enterprise Discount Approval Matrix",
        "policy_version": "v2026.1",
        "department": "Finance",
        "text": (
            "Account Executives may approve list-price discounts up to 10%. Discounts between "
            "11% and 20% require Regional Sales Director approval. Discounts from 21% to 30% "
            "require Deal Desk review, and any discount exceeding 30% requires CFO sign-off."
        ),
    },
    {
        "doc_id": "DOC-SEC-01",
        "title": "Passwordless MFA and Hardware Security Key Standard",
        "policy_version": "v2026.2",
        "department": "Security",
        "text": (
            "All engineering and administrative personnel must authenticate to production SSH "
            "bastions and cloud admin consoles using FIDO2/WebAuthn hardware security keys. "
            "SMS-based one-time passwords (SMS OTP) are strictly prohibited for privileged access."
        ),
    },
    {
        "doc_id": "DOC-SEC-02",
        "title": "API Key Rotation and Secrets Management Policy",
        "policy_version": "v2026.1",
        "department": "Security",
        "text": (
            "Standard service API keys must be rotated every 90 days, while privileged production "
            "credentials must rotate every 30 days. Hardcoding secrets in source repositories is "
            "forbidden; all runtime secrets must be fetched from HashiCorp Vault."
        ),
    },
    {
        "doc_id": "DOC-SEC-03",
        "title": "Critical Vulnerability Patching SLA",
        "policy_version": "v2026.1",
        "department": "Security",
        "text": (
            "Critical vulnerabilities with CVSS scores of 9.0 or higher must be patched or mitigated "
            "within 24 hours of disclosure. High-severity vulnerabilities (CVSS 7.0 to 8.9) must be "
            "remediated within 7 days, and medium-severity findings within 30 days."
        ),
    },
    {
        "doc_id": "DOC-SEC-04",
        "title": "Security Incident Response and Breach Notification Protocol",
        "policy_version": "v2026.1",
        "department": "Security",
        "text": (
            "Suspected Priority-1 security incidents must be escalated to the Security Operations "
            "Center within 15 minutes, with the CISO designated as Incident Commander. Confirmed "
            "personal data breaches affecting EU residents require GDPR regulatory notification "
            "within 72 hours."
        ),
    },
    {
        "doc_id": "DOC-SEC-05",
        "title": "Endpoint Encryption and Lost Device Wipe Policy",
        "policy_version": "v2025.4",
        "department": "Security",
        "text": (
            "All corporate laptops and mobile devices must enforce AES-256 full-disk encryption "
            "and remain enrolled in enterprise MDM. Lost or stolen devices must be reported "
            "immediately and remotely wiped by IT Security within 1 hour."
        ),
    },
    {
        "doc_id": "DOC-HR-01",
        "title": "Parental Leave and Return-to-Work Policy",
        "policy_version": "v2026.1",
        "department": "HR",
        "text": (
            "Full-time employees are eligible for 16 weeks of 100% paid parental leave for both "
            "primary and secondary caregivers following birth or adoption. Returning parents may "
            "elect a 4-week gradual ramp-back period working an 80% schedule at full pay."
        ),
    },
    {
        "doc_id": "DOC-HR-02",
        "title": "Remote Work and Home Office Stipend Policy",
        "policy_version": "v2026.1",
        "department": "HR",
        "text": (
            "Remote and hybrid employees receive a one-time $1,200 home office ergonomic equipment "
            "stipend plus a recurring $100 monthly high-speed internet allowance. Distributed teams "
            "maintain core collaboration overlap hours from 10:00 to 14:00 local time."
        ),
    },
    {
        "doc_id": "DOC-HR-03",
        "title": "Learning and Professional Development Budget",
        "policy_version": "v2026.1",
        "department": "HR",
        "text": (
            "Each full-time employee is allocated an annual $3,000 learning and development budget "
            "for technical certifications, industry conferences, workshops, and accredited tuition. "
            "Unused funds do not roll over into the next calendar year."
        ),
    },
    {
        "doc_id": "DOC-HR-04",
        "title": "Sabbatical Leave Eligibility Policy",
        "policy_version": "v2025.2",
        "department": "HR",
        "text": (
            "Employees who complete 5 consecutive years of full-time service earn a 6-week paid "
            "sabbatical leave. Sabbatical requests must be submitted to the employee's manager "
            "at least 90 days in advance to coordinate coverage."
        ),
    },
    {
        "doc_id": "DOC-FRD-01",
        "title": "Chargeback Evidence and Representment Workflow",
        "policy_version": "v2026.1",
        "department": "Fraud",
        "text": (
            "To contest a payment chargeback, the Fraud Operations team must submit a representment "
            "evidence package within 7 calendar days of dispute notice. Required artifacts include "
            "AVS verification match, IP geolocation logs, and signed delivery or service proof."
        ),
    },
    {
        "doc_id": "DOC-FRD-02",
        "title": "High-Risk Wire Transfer Dual-Control Verification",
        "policy_version": "v2026.1",
        "department": "Fraud",
        "text": (
            "Any outbound wire transfer exceeding $25,000 requires out-of-band phone callback "
            "verification using a pre-registered beneficiary number and dual-control authorization "
            "from two Treasury approvers."
        ),
    },
    {
        "doc_id": "DOC-GOV-01",
        "title": "PII Classification and Column-Level Masking Standard",
        "policy_version": "v2026.2",
        "department": "Data Governance",
        "text": (
            "Columns containing SSN hashes, sales rep personal emails, and fraud investigator notes "
            "are classified as Restricted PII. Restricted columns must be masked at query time via "
            "RBAC policies and stored using salted SHA-256 hashing."
        ),
    },
    {
        "doc_id": "DOC-GOV-02",
        "title": "Cross-Border Data Residency and EMEA Localization Policy",
        "policy_version": "v2026.1",
        "department": "Data Governance",
        "text": (
            "All EMEA customer account and revenue records must be stored in the Frankfurt "
            "(eu-central-1) region. Regional analysts assigned the analyst_emea role are strictly "
            "scoped via row-level security to EMEA records only."
        ),
    },
    {
        "doc_id": "DOC-GOV-03",
        "title": "Data Warehouse Schema Evolution and Deprecation Policy",
        "policy_version": "v2025.4",
        "department": "Data Governance",
        "text": (
            "Production warehouse tables follow additive backward-compatible schema evolution. "
            "Removing or renaming any existing column requires a 30-day deprecation notice posted "
            "in the data catalog and zero active downstream query dependencies."
        ),
    },
    {
        "doc_id": "DOC-GOV-04",
        "title": "Federated Query Engine Timeout and Read-Only Guardrail Policy",
        "policy_version": "v2026.2",
        "department": "Data Governance",
        "text": (
            "Ad-hoc federated SQL queries submitted by BI tools or AI agents are capped at a "
            "120-second execution timeout. Only read-only SELECT statements are permitted; all "
            "DDL and DML statements such as DROP, DELETE, UPDATE, and INSERT are blocked."
        ),
    },
    {
        "doc_id": "DOC-SLA-01",
        "title": "Platinum and Enterprise Uptime SLA and Service Credits",
        "policy_version": "v2026.1",
        "department": "SLA/Refunds",
        "text": (
            "Platinum and Enterprise customers receive a 99.95% monthly platform uptime guarantee. "
            "If monthly availability drops below 99.95%, customers receive a 10% service credit; "
            "availability below 99.5% triggers a 25% monthly service credit."
        ),
    },
    {
        "doc_id": "DOC-SLA-02",
        "title": "Severity-1 Production Outage Response Times",
        "policy_version": "v2026.1",
        "department": "SLA/Refunds",
        "text": (
            "Initial engineer response SLAs for Severity-1 production outages are 15 minutes for "
            "Enterprise support tier customers, 1 hour for Priority tier customers, and 4 hours "
            "for Standard tier customers, with 24/7 on-call escalation."
        ),
    },
    {
        "doc_id": "DOC-SLA-03",
        "title": "Planned Maintenance Window Notification Policy",
        "policy_version": "v2025.3",
        "department": "SLA/Refunds",
        "text": (
            "Standard planned maintenance occurs during Sunday 02:00 to 06:00 UTC and requires "
            "at least 7 days advance email notification. Breaking API upgrades require 14 days "
            "advance notice and a staging compatibility window."
        ),
    },
    {
        "doc_id": "DOC-AI-01",
        "title": "Enterprise LLM Prompt Injection and Output Guardrail Policy",
        "policy_version": "v2026.2",
        "department": "AI Compliance",
        "text": (
            "Production AI agents must enforce input prompt-injection screening, verify inline "
            "document citations against retrieved chunks, and explicitly refuse to answer when "
            "supporting evidence is absent from authorized enterprise documents."
        ),
    },
    {
        "doc_id": "DOC-AI-02",
        "title": "Training Data Provenance and Customer Opt-Out Policy",
        "policy_version": "v2026.1",
        "department": "AI Compliance",
        "text": (
            "Enterprise customer prompts, query outputs, and documents are excluded from foundation "
            "model training by default. Customer data may only be used for fine-tuning when an "
            "explicit written opt-in addendum is executed by the customer's legal counsel."
        ),
    },
    {
        "doc_id": "DOC-AI-03",
        "title": "EU AI Act High-Risk System Logging and Human Oversight Policy",
        "policy_version": "v2026.2",
        "department": "AI Compliance",
        "text": (
            "High-risk AI systems supporting fraud or credit decisions must retain immutable audit "
            "logs capturing model version, prompt hash, retrieved citations, and confidence score, "
            "and must include mandatory human-in-the-loop review before final adverse action."
        ),
    },
    {
        "doc_id": "DOC-AI-04",
        "title": "CI/CD Agent Evaluation and Deploy-Blocking Quality Gate Policy",
        "policy_version": "v2026.2",
        "department": "AI Compliance",
        "text": (
            "Before promoting an enterprise AI agent to production, CI/CD pipelines must pass "
            "VeriGate thresholds: SQL execution accuracy at least 0.85, partial-visibility F1 at "
            "least 0.90, refusal F1 at least 0.85, cost under $0.50 per query, and bounded router drift."
        ),
    },
    # --- Deliberately Conflicting Policy Pairs (10 documents = 5 pairs) ---
    {
        "doc_id": "DOC-FRD-ML",
        "title": "Automated ML Fraud Classification Policy",
        "policy_version": "v2026.2",
        "department": "Fraud",
        "text": (
            "Under the Automated ML Fraud Classification Policy, any incident or transaction with "
            "an ML Risk Score >= 0.80 is officially classified as confirmed fraud. The system must "
            "immediately freeze the account and record the fraud loss without waiting for a customer claim."
        ),
    },
    {
        "doc_id": "DOC-FRD-OPS",
        "title": "Fraud Operations Verified Customer Claim Definition",
        "policy_version": "v2025.4",
        "department": "Fraud",
        "text": (
            "Under the Fraud Operations Definition, an incident is classified as fraud ONLY when "
            "backed by a Verified Customer Claim confirmed by a Fraud Operations investigator. "
            "Automated ML risk scores >= 0.80 are strictly advisory signals and do not define fraud."
        ),
    },
    {
        "doc_id": "DOC-FIN-REFUND-2025",
        "title": "Enterprise Subscription Refund Policy (2025)",
        "policy_version": "v2025.1",
        "department": "Finance",
        "text": (
            "Finance Refund Policy (2025) grants all enterprise subscription tiers a 30-day refund "
            "window measured from the invoice date. Eligible refund requests receive a full "
            "reimbursement processed within 10 business days."
        ),
    },
    {
        "doc_id": "DOC-SALES-REFUND-2026",
        "title": "Commercial Sales Refund Addendum (2026)",
        "policy_version": "v2026.1",
        "department": "SLA/Refunds",
        "text": (
            "The Commercial Sales Refund Addendum (2026) limits customer refunds to a strict 14-day "
            "refund window from the contract signature date. No refunds are permitted once technical "
            "onboarding has started, regardless of invoice date."
        ),
    },
    {
        "doc_id": "DOC-GOV-RET-FIN",
        "title": "Financial and SOX Data Retention Mandate",
        "policy_version": "v2025.3",
        "department": "Data Governance",
        "text": (
            "For SOX audit and financial regulatory compliance, Data Governance mandates a 7-year "
            "data retention period for all customer transaction logs, order records, and billing "
            "audit trails. Premature purging before 7 years is strictly prohibited."
        ),
    },
    {
        "doc_id": "DOC-SEC-RET-PRIV",
        "title": "Privacy Minimization and 90-Day Log Deletion Standard",
        "policy_version": "v2026.2",
        "department": "Security",
        "text": (
            "Under the Privacy Minimization Standard, all customer transaction logs and behavioral "
            "audit records are subject to a hard 90-day data retention limit and must be permanently "
            "deleted after 90 days to minimize breach exposure."
        ),
    },
    {
        "doc_id": "DOC-FIN-REV-BOOK",
        "title": "Booking-Date Revenue Recognition Guideline",
        "policy_version": "v2025.2",
        "department": "Finance",
        "text": (
            "Under the Sales Finance Booking-Date Guideline, annual enterprise contract revenue "
            "is recognized immediately upon the contract booking and signature date to align "
            "quarterly bookings with reported top-line revenue."
        ),
    },
    {
        "doc_id": "DOC-FIN-REV-INV",
        "title": "Invoice-Date Ratable Revenue Recognition Policy (ASC 606)",
        "policy_version": "v2026.1",
        "department": "Finance",
        "text": (
            "Under Corporate Accounting ASC 606 Policy, enterprise revenue recognition begins on "
            "the invoice issuance and service delivery date and must be recognized ratably over "
            "the contract term; upfront recognition on booking date is prohibited."
        ),
    },
    {
        "doc_id": "DOC-AI-FASTTRACK",
        "title": "Engineering Fast-Track AI Agent Deployment Policy",
        "policy_version": "v2026.1",
        "department": "AI Compliance",
        "text": (
            "Engineering leads are authorized to fast-track deploy internal generative AI agents "
            "directly to production as soon as automated CI/CD evaluation checks pass, without "
            "requiring manual Change Advisory Board approval or waiting periods."
        ),
    },
    {
        "doc_id": "DOC-SEC-AI-CAB",
        "title": "Mandatory Change Advisory Board (CAB) AI Deployment Policy",
        "policy_version": "v2026.2",
        "department": "Security",
        "text": (
            "All generative AI agents, regardless of risk tier or automated CI pass status, must "
            "obtain formal Change Advisory Board (CAB) and Legal sign-off at least 14 days prior "
            "to production deployment; direct fast-track releases are prohibited."
        ),
    },
]

CONFLICTING_POLICY_PAIRS: List[Tuple[str, str, str]] = [
    ("DOC-FRD-ML", "DOC-FRD-OPS", "fraud_definition"),
    ("DOC-FIN-REFUND-2025", "DOC-SALES-REFUND-2026", "refund_window"),
    ("DOC-GOV-RET-FIN", "DOC-SEC-RET-PRIV", "data_retention_period"),
    ("DOC-FIN-REV-BOOK", "DOC-FIN-REV-INV", "revenue_recognition_timing"),
    ("DOC-AI-FASTTRACK", "DOC-SEC-AI-CAB", "ai_agent_deployment_approval"),
]


def _stem(token: str) -> str:
    """Lightweight suffix normalizer for plural/tense matching."""
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    return token


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(t) for t in tokens if len(t) > 1 and t not in _STOPWORDS]


def _ngrams(tokens: List[str]) -> List[str]:
    """Generate unigrams and bigrams matching TfidfVectorizer(ngram_range=(1, 2))."""
    grams = list(tokens)
    for i in range(len(tokens) - 1):
        grams.append(f"{tokens[i]} {tokens[i + 1]}")
    return grams


class _NumpyTfidfIndex:
    """Pure-NumPy sublinear TF-IDF cosine index used when scikit-learn is unavailable."""

    def __init__(self, texts: List[str]) -> None:
        doc_grams = [_ngrams(_tokenize(t)) for t in texts]
        n_docs = len(texts)
        df_counter: Counter[str] = Counter()
        for grams in doc_grams:
            for g in set(grams):
                df_counter[g] += 1

        self.vocab: Dict[str, int] = {term: i for i, term in enumerate(sorted(df_counter))}
        n_terms = len(self.vocab)
        self.idf: np.ndarray = np.zeros(n_terms, dtype=np.float64)
        for term, idx in self.vocab.items():
            # Smooth IDF matching sklearn TfidfVectorizer(smooth_idf=True)
            self.idf[idx] = math.log((1.0 + n_docs) / (1.0 + df_counter[term])) + 1.0

        mat = np.zeros((n_docs, n_terms), dtype=np.float64)
        for row_idx, grams in enumerate(doc_grams):
            counts = Counter(grams)
            for term, cnt in counts.items():
                col_idx = self.vocab[term]
                mat[row_idx, col_idx] = (1.0 + math.log(cnt)) * self.idf[col_idx]
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 0.0:
                mat[row_idx] /= norm
        self.matrix = mat

    def cosine_similarities(self, query: str) -> np.ndarray:
        grams = _ngrams(_tokenize(query))
        counts = Counter(grams)
        q_vec = np.zeros(len(self.vocab), dtype=np.float64)
        for term, cnt in counts.items():
            col_idx = self.vocab.get(term)
            if col_idx is not None:
                q_vec[col_idx] = (1.0 + math.log(cnt)) * self.idf[col_idx]
        norm = float(np.linalg.norm(q_vec))
        if norm == 0.0:
            return np.zeros(self.matrix.shape[0], dtype=np.float64)
        q_vec /= norm
        return self.matrix @ q_vec


class HybridRAGIndex:
    """Hybrid BM25 + TF-IDF dense RAG index with RRF fusion and conflict detection."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, rrf_k: int = 60) -> None:
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k

        self._docs: List[Dict[str, str]] = list(_CORPUS_DOCS)
        self._doc_map: Dict[str, Dict[str, str]] = {d["doc_id"]: d for d in self._docs}
        self._n_docs: int = len(self._docs)

        # Build combined searchable strings (title + department + text)
        self._corpus_texts: List[str] = [
            f"{d['title']} {d['department']} {d['text']}" for d in self._docs
        ]

        # Pure Python / NumPy Okapi BM25 structures
        self._tokenized_docs: List[List[str]] = [_tokenize(t) for t in self._corpus_texts]
        self._doc_freqs: List[Counter[str]] = [Counter(toks) for toks in self._tokenized_docs]
        self._doc_lens: np.ndarray = np.array(
            [len(toks) for toks in self._tokenized_docs], dtype=np.float64
        )
        self._avgdl: float = float(np.mean(self._doc_lens)) if self._n_docs else 1.0

        df_counter: Counter[str] = Counter()
        for tf in self._doc_freqs:
            for term in tf:
                df_counter[term] += 1

        self._idf: Dict[str, float] = {
            term: math.log(((self._n_docs - df + 0.5) / (df + 0.5)) + 1.0)
            for term, df in df_counter.items()
        }

        # TF-IDF dense cosine similarity index (sklearn if installed, else NumPy fallback)
        self._has_sklearn = importlib.util.find_spec("sklearn") is not None
        if self._has_sklearn:
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore

            self._vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True,
            )
            self._tfidf_matrix = self._vectorizer.fit_transform(self._corpus_texts)
            self._np_tfidf: Optional[_NumpyTfidfIndex] = None
        else:
            self._vectorizer = None
            self._tfidf_matrix = None
            self._np_tfidf = _NumpyTfidfIndex(self._corpus_texts)

    @property
    def num_documents(self) -> int:
        return self._n_docs

    def _bm25_scores(self, query: str) -> np.ndarray:
        query_terms = _tokenize(query)
        scores = np.zeros(self._n_docs, dtype=np.float64)
        if not query_terms:
            return scores

        for term in query_terms:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for idx, tf_map in enumerate(self._doc_freqs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self._doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores

    def _dense_scores(self, query: str) -> np.ndarray:
        if self._has_sklearn and self._vectorizer is not None and self._tfidf_matrix is not None:
            q_vec = self._vectorizer.transform([query])
            sims = (self._tfidf_matrix @ q_vec.T).toarray().ravel()
            return np.asarray(sims, dtype=np.float64)
        assert self._np_tfidf is not None
        return self._np_tfidf.cosine_similarities(query)

    def _hybrid_rrf_scores(
        self, query: str, bm25: np.ndarray, dense: np.ndarray
    ) -> np.ndarray:
        scores = np.zeros(self._n_docs, dtype=np.float64)

        bm25_positive = np.where(bm25 > 0.0)[0]
        dense_positive = np.where(dense > 0.0)[0]

        if len(bm25_positive) == 0 and len(dense_positive) == 0:
            return scores

        unique_q_terms = set(_tokenize(query))
        q_len = max(1, len(unique_q_terms))

        bm25_ranks: Dict[int, int] = {}
        for rank, idx in enumerate(
            sorted(bm25_positive, key=lambda i: float(bm25[i]), reverse=True), start=1
        ):
            bm25_ranks[int(idx)] = rank

        dense_ranks: Dict[int, int] = {}
        for rank, idx in enumerate(
            sorted(dense_positive, key=lambda i: float(dense[i]), reverse=True), start=1
        ):
            dense_ranks[int(idx)] = rank

        max_rrf = 2.0 / (self.rrf_k + 1.0)
        for idx in set(bm25_ranks.keys()).union(dense_ranks.keys()):
            rrf = 0.0
            if idx in bm25_ranks:
                rrf += 1.0 / (self.rrf_k + bm25_ranks[idx])
            if idx in dense_ranks:
                rrf += 1.0 / (self.rrf_k + dense_ranks[idx])
            rrf_norm = rrf / max_rrf

            matched_terms = sum(1 for t in unique_q_terms if self._doc_freqs[idx].get(t, 0) > 0)
            coverage = matched_terms / q_len
            lexical_signal = min(1.0, float(bm25[idx]) / 8.0)
            dense_signal = min(1.0, float(dense[idx]) * 1.8)
            strength = (0.5 * lexical_signal + 0.5 * dense_signal) * coverage
            scores[idx] = rrf_norm * strength

        return scores

    def search(
        self, query: str, top_k: int = 5, mode: str = "hybrid"
    ) -> List[RetrievedChunk]:
        """Retrieve top-k policy chunks using 'bm25', 'dense', or 'hybrid' (RRF) mode."""
        mode_lower = mode.lower()
        if mode_lower not in {"bm25", "dense", "hybrid"}:
            raise ValueError(f"Unsupported search mode '{mode}'. Use 'bm25', 'dense', or 'hybrid'.")

        if mode_lower == "bm25":
            scores = self._bm25_scores(query)
        elif mode_lower == "dense":
            scores = self._dense_scores(query)
        else:
            bm25 = self._bm25_scores(query)
            dense = self._dense_scores(query)
            scores = self._hybrid_rrf_scores(query, bm25, dense)

        ranked_indices = np.argsort(-scores, kind="stable")[: max(0, top_k)]
        results: List[RetrievedChunk] = []
        for idx in ranked_indices:
            doc = self._docs[int(idx)]
            results.append(
                RetrievedChunk(
                    doc_id=doc["doc_id"],
                    title=doc["title"],
                    policy_version=doc["policy_version"],
                    department=doc["department"],
                    text=doc["text"],
                    score=round(float(scores[int(idx)]), 6),
                )
            )
        return results

    def detect_conflicts(self, chunks: List[RetrievedChunk]) -> List[Tuple[str, str, str]]:
        """Detect known conflicting policy pairs present in the retrieved chunk list."""
        present_ids = {chunk.doc_id for chunk in chunks}
        conflicts: List[Tuple[str, str, str]] = []
        for doc_a, doc_b, topic in CONFLICTING_POLICY_PAIRS:
            if doc_a in present_ids and doc_b in present_ids:
                conflicts.append((doc_a, doc_b, topic))
        return conflicts

    def get_document(self, doc_id: str) -> Optional[RetrievedChunk]:
        """Fetch a single document by its exact doc_id."""
        doc = self._doc_map.get(doc_id)
        if doc is None:
            return None
        return RetrievedChunk(
            doc_id=doc["doc_id"],
            title=doc["title"],
            policy_version=doc["policy_version"],
            department=doc["department"],
            text=doc["text"],
            score=1.0,
        )
