"""Physics-inspired forensic stylometry & n-gram authorship expert."""

from __future__ import annotations

import bz2
import re
import zlib
from collections import Counter
from typing import Iterable

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

LABELS = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]


def extract_forensic_features(texts: Iterable[str]) -> np.ndarray:
    """Extract information-theoretic, Unicode, punctuation, and rhythmic features."""
    feats = []
    for raw in texts:
        t = "" if raw is None else str(raw)
        n_char = max(len(t), 1)
        words = t.split()
        n_word = max(len(words), 1)
        sents = [s for s in re.split(r"[.!?]+", t) if s.strip()]
        n_sent = max(len(sents), 1)

        # Kolmogorov complexity / compressibility proxies
        b = t.encode("utf-8", errors="replace")
        nb = max(len(b), 1)
        zlib_ratio = len(zlib.compress(b, level=6)) / nb
        bz2_ratio = len(bz2.compress(b, compresslevel=6)) / nb

        # Unicode & punctuation forensics (per 100 chars)
        scale = 100.0 / n_char
        em_dash = t.count("—") * scale
        en_dash = t.count("–") * scale
        hyphen = t.count("-") * scale
        curly_q = (t.count("“") + t.count("”") + t.count("’") + t.count("‘")) * scale
        straight_q = (t.count('"') + t.count("'")) * scale
        colon = t.count(":") * scale
        semi = t.count(";") * scale
        comma = t.count(",") * scale
        ellip_u = t.count("…") * scale
        ellip_a = t.count("...") * scale
        parens = (t.count("(") + t.count(")")) * scale
        newlines = t.count("\n") * scale
        digits = sum(ch.isdigit() for ch in t) * scale

        # Word & sentence rhythm
        wlens = [len(w) for w in words] or [0]
        slens = [len(s.split()) for s in sents] or [0]
        w_mean, w_std = float(np.mean(wlens)), float(np.std(wlens))
        s_mean, s_std = float(np.mean(slens)), float(np.std(slens))

        # Lexical spectrum & Shannon word entropy
        low_words = [w.lower().strip(".,!?;:\"'()[]—–") for w in words]
        cnt = Counter(low_words)
        ttr = len(cnt) / n_word
        hapax = sum(1 for v in cnt.values() if v == 1) / n_word
        probs = np.array(list(cnt.values()), dtype=np.float64) / n_word
        shannon_h = float(-np.sum(probs * np.log2(probs + 1e-12)))
        cap_rate = sum(1 for w in words if w and w[0].isupper()) / n_word
        long_word_rate = sum(1 for w in words if len(w) >= 8) / n_word

        feats.append(
            [
                np.log1p(n_char),
                np.log1p(n_word),
                np.log1p(n_sent),
                zlib_ratio,
                bz2_ratio,
                em_dash,
                en_dash,
                hyphen,
                curly_q,
                straight_q,
                colon,
                semi,
                comma,
                ellip_u,
                ellip_a,
                parens,
                newlines,
                digits,
                w_mean,
                w_std,
                s_mean,
                s_std,
                ttr,
                hapax,
                shannon_h,
                cap_rate,
                long_word_rate,
            ]
        )
    return np.asarray(feats, dtype=np.float32)


class ForensicExpert:
    """High-dimensional char/word TF-IDF + forensic physics SGD log-loss classifier."""

    def __init__(
        self,
        char_max_features: int = 400_000,
        word_max_features: int = 200_000,
        forensic_weight: float = 0.08,
        alpha: float = 2e-6,
        max_iter: int = 30,
        seed: int = 42,
    ) -> None:
        self.v_char = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 5),
            min_df=3,
            sublinear_tf=True,
            lowercase=False,
            max_features=char_max_features,
            dtype=np.float32,
        )
        self.v_word = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=3,
            sublinear_tf=True,
            lowercase=True,
            token_pattern=r"(?u)\b\w+\b|[^\w\s]",
            max_features=word_max_features,
            dtype=np.float32,
        )
        self.scaler = StandardScaler()
        self.forensic_weight = forensic_weight
        self.clf = SGDClassifier(
            loss="log_loss",
            alpha=alpha,
            max_iter=max_iter,
            tol=None,
            random_state=seed,
            n_jobs=4,
        )

    def _featurize(self, texts: list[str], fit: bool = False) -> csr_matrix:
        if fit:
            Xc = self.v_char.fit_transform(texts)
            Xw = self.v_word.fit_transform(texts)
            Xf = self.scaler.fit_transform(extract_forensic_features(texts))
        else:
            Xc = self.v_char.transform(texts)
            Xw = self.v_word.transform(texts)
            Xf = self.scaler.transform(extract_forensic_features(texts))
        Xf_sp = csr_matrix((Xf * self.forensic_weight).astype(np.float32))
        return hstack([Xc, Xw, Xf_sp]).tocsr()

    def fit(self, texts: list[str], y: np.ndarray, sample_weight: np.ndarray | None = None) -> "ForensicExpert":
        X = self._featurize(texts, fit=True)
        self.clf.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_log_proba(self, texts: list[str]) -> np.ndarray:
        X = self._featurize(texts, fit=False)
        return self.clf.predict_log_proba(X).astype(np.float32)
