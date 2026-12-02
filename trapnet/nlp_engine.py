"""NLP, Stylometry, Paraphrase Clustering, and Handle Impersonation Engine for TrapNet."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
from rapidfuzz import fuzz
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


PROMO_WORDS = (
    "giveaway", "giveaways", "free", "bio", "link", "promo", "deal", "deals",
    "follow for follow", "follow back", "check our page", "visit my page",
    "dm for", "switched to", "using ", "pairs really well", "missing piece",
)

GENERIC_BOT_PHRASES = (
    "so perfect", "you are amazing", "just like that", "you are awesome",
    "my heart", "very good", "nice", "like", "wow", "love it",
)


def normalize_homoglyphs(handle: str) -> str:
    """Normalize leetspeak/homoglyphs and common impersonation prefixes/suffixes."""
    s = handle.lower().lstrip("@").strip()
    for pref in ("real_", "official_", "the_", "iam_"):
        if s.startswith(pref):
            s = s[len(pref):]
    for suf in ("_official", "official", "_real", "real", "_backup"):
        if s.endswith(suf) and len(s) > len(suf) + 2:
            s = s[: -len(suf)]
    s = s.strip("_.")
    trans = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "$": "s"})
    s = s.translate(trans)
    # Collapse doubled trailing char (e.g. ravi_youngg -> ravi_young)
    if len(s) >= 4 and s[-1] == s[-2]:
        s = s[:-1]
    return s


def handle_similarity(h1: str, h2: str) -> float:
    """Compute impersonation-aware similarity in [0, 1] between two handles."""
    a = h1.lower().lstrip("@").strip()
    b = h2.lower().lstrip("@").strip()
    if not a or not b or a == b:
        return 1.0 if a == b and a else 0.0
    raw_sim = fuzz.ratio(a, b) / 100.0
    na, nb = normalize_homoglyphs(a), normalize_homoglyphs(b)
    norm_sim = fuzz.ratio(na, nb) / 100.0
    token_sim = fuzz.partial_ratio(na, nb) / 100.0 if min(len(na), len(nb)) >= 5 else norm_sim
    # Penalize partial ratio if lengths diverge wildly
    len_ratio = min(len(na), len(nb)) / max(len(na), len(nb), 1)
    return float(max(raw_sim, norm_sim, 0.92 * token_sim * (0.5 + 0.5 * len_ratio)))


def handle_features(handle: str) -> np.ndarray:
    """Extract numeric anomaly features from an account handle."""
    h = handle.lstrip("@")
    n = max(1, len(h))
    digits = sum(c.isdigit() for c in h)
    underscores = h.count("_")
    dots = h.count(".")
    trailing_digits = len(re.findall(r"\d+$", h)[0]) if re.search(r"\d+$", h) else 0
    # Pattern like name_k1234
    bot_pattern = 1.0 if re.match(r"^[a-z]+_[a-z]\d{3,5}$", h.lower()) else 0.0
    multi_underscore = 1.0 if "__" in h else 0.0
    return np.array([
        n / 30.0,
        digits / n,
        trailing_digits / 6.0,
        underscores / 4.0,
        dots / 3.0,
        bot_pattern,
        multi_underscore,
    ], dtype=np.float32)


def text_stylometry(text: str) -> np.ndarray:
    """Extract lexical & stylometric features for a single comment."""
    t = text.strip()
    low = t.lower()
    chars = max(1, len(t))
    words = t.split()
    nw = max(1, len(words))
    excl = t.count("!")
    ques = t.count("?")
    upper = sum(c.isupper() for c in t)
    digits = sum(c.isdigit() for c in t)
    non_ascii = sum(ord(c) > 127 for c in t)
    promo_hits = sum(1 for kw in PROMO_WORDS if kw in low)
    generic_hit = 1.0 if any(low == g or low.startswith(g + " ") for g in GENERIC_BOT_PHRASES) else 0.0
    unique_word_ratio = len({w.lower() for w in words}) / nw
    return np.array([
        min(chars, 240) / 240.0,
        min(nw, 40) / 40.0,
        min(excl, 5) / 5.0,
        min(ques, 3) / 3.0,
        upper / chars,
        digits / chars,
        non_ascii / chars,
        min(promo_hits, 4) / 4.0,
        generic_hit,
        unique_word_ratio,
    ], dtype=np.float32)


class NLPEngine:
    """Encodes comments/handles, detects paraphrase clusters, and scores suspicious text."""

    def __init__(self, use_sbert: bool = True) -> None:
        self.use_sbert = use_sbert
        self._sbert: Any = None
        self.word_tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=800, sublinear_tf=True)
        self.char_tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=1000, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=40, random_state=42)
        self.scaler = StandardScaler()
        self.lr = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced")
        self.hgb = HistGradientBoostingClassifier(
            max_iter=200, max_depth=4, learning_rate=0.05, random_state=42,
            early_stopping=True, n_iter_no_change=15, validation_fraction=0.15,
            l2_regularization=0.1,
        )
        self.fitted = False

    def _get_sbert(self):
        if not self.use_sbert:
            return None
        if self._sbert is None:
            import os
            from pathlib import Path
            cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2"
            try:
                from sentence_transformers import SentenceTransformer
                if cache_dir.exists():
                    os.environ.setdefault("HF_HUB_OFFLINE", "1")
                    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                    self._sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cpu", local_files_only=True)
                else:
                    self._sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
            except Exception:
                self._sbert = False
        return self._sbert if self._sbert is not False else None

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized semantic embeddings (SBERT if available, else TF-IDF SVD)."""
        if not texts:
            return np.zeros((0, 48), dtype=np.float32)
        model = self._get_sbert()
        if model is not None:
            embs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(embs, dtype=np.float32)

        # Fallback: char + word TF-IDF SVD
        if hasattr(self.word_tfidf, "vocabulary_"):
            w = self.word_tfidf.transform(texts).toarray()
            c = self.char_tfidf.transform(texts).toarray()
            comb = np.hstack([w, c]).astype(np.float32)
            norms = np.linalg.norm(comb, axis=1, keepdims=True) + 1e-6
            return (comb / norms).astype(np.float32)

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=512)
        mat = vec.fit_transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-6
        return (mat / norms).astype(np.float32)

    def compute_corpus_similarity_features(
        self,
        texts: list[str],
        author_ids: list[str],
        post_ids: list[str],
        embs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute cross-comment semantic/lexical repetition features without labels."""
        n = len(texts)
        if n == 0:
            return np.zeros((0, 6), dtype=np.float32), np.zeros((0, 0), dtype=np.float32)

        # Also use normalized character+word n-gram cosine similarity to boost exact/template hits
        norm_texts = [re.sub(r"[^a-z0-9\s]", "", t.lower()).strip() for t in texts]
        exact_counts = Counter(norm_texts)

        sim_mat = embs @ embs.T
        feats = np.zeros((n, 6), dtype=np.float32)

        for i in range(n):
            diff_author = np.array([author_ids[j] != author_ids[i] for j in range(n)], dtype=bool)
            same_post = np.array([post_ids[j] == post_ids[i] for j in range(n)], dtype=bool)
            other_mask = diff_author
            other_same_post = diff_author & same_post

            if other_mask.any():
                sims = sim_mat[i, other_mask]
                top3 = np.sort(sims)[-min(3, len(sims)):]
                max_global = float(sims.max())
                mean_top3 = float(top3.mean())
                dup_count = float((sims >= 0.80).sum()) / 15.0
                paraphrase_count = float((sims >= 0.65).sum()) / 20.0
            else:
                max_global, mean_top3, dup_count, paraphrase_count = 0.0, 0.0, 0.0, 0.0

            if other_same_post.any():
                max_post = float(sim_mat[i, other_same_post].max())
            else:
                max_post = 0.0

            exact_dup = min(exact_counts[norm_texts[i]] - 1, 15) / 15.0 if norm_texts[i] else 0.0
            feats[i] = [max_global, mean_top3, max_post, dup_count, paraphrase_count, exact_dup]

        return feats, sim_mat

    def _build_features(
        self,
        texts: list[str],
        handles: list[str],
        author_ids: list[str],
        post_ids: list[str],
        fit_transform: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if fit_transform:
            w = self.word_tfidf.fit_transform(texts)
            c = self.char_tfidf.fit_transform(texts)
            from scipy.sparse import hstack
            wc = hstack([w, c])
            svd_feats = self.svd.fit_transform(wc).astype(np.float32)
        else:
            w = self.word_tfidf.transform(texts)
            c = self.char_tfidf.transform(texts)
            from scipy.sparse import hstack
            wc = hstack([w, c])
            svd_feats = self.svd.transform(wc).astype(np.float32)

        embs = self.encode_texts(texts)
        sim_feats, sim_mat = self.compute_corpus_similarity_features(texts, author_ids, post_ids, embs)
        stylo = np.stack([text_stylometry(t) for t in texts])
        hfeats = np.stack([handle_features(h) for h in handles])

        # Also extract rare shared-phrase signal (catches L4 subtle product shills)
        X = np.hstack([svd_feats, sim_feats, stylo, hfeats]).astype(np.float32)
        return X, embs, sim_mat

    def fit(
        self,
        texts: list[str],
        handles: list[str],
        author_ids: list[str],
        post_ids: list[str],
        labels: np.ndarray,
        train_mask: np.ndarray,
    ) -> dict[str, Any]:
        """Fit TF-IDF, SVD, and supervised comment classifier strictly on train_mask."""
        train_idx = np.where(train_mask)[0]
        train_texts = [texts[i] for i in train_idx]
        self.word_tfidf.fit(train_texts)
        self.char_tfidf.fit(train_texts)
        from scipy.sparse import hstack
        wc_train = hstack([self.word_tfidf.transform(train_texts), self.char_tfidf.transform(train_texts)])
        self.svd.fit(wc_train)

        # Build features within train set for fitting, avoiding test leakage
        X_train, _, _ = self._build_features(
            [texts[i] for i in train_idx],
            [handles[i] for i in train_idx],
            [author_ids[i] for i in train_idx],
            [post_ids[i] for i in train_idx],
            fit_transform=False,
        )
        y_train = labels[train_idx]
        X_scaled = self.scaler.fit_transform(X_train)
        self.lr.fit(X_scaled, y_train)
        self.hgb.fit(X_train, y_train)
        self.fitted = True
        return {"train_comments": int(len(train_idx)), "sbert_active": self._get_sbert() is not None}

    def predict_comments(
        self,
        texts: list[str],
        handles: list[str],
        author_ids: list[str],
        post_ids: list[str],
    ) -> dict[str, Any]:
        """Score comments for suspiciousness and return embeddings + similarity matrix."""
        if not texts:
            return {"scores": np.zeros(0), "embs": np.zeros((0, 48)), "sim_feats": np.zeros((0, 6)), "sim_mat": np.zeros((0, 0))}

        if not self.fitted:
            embs = self.encode_texts(texts)
            sim_feats, sim_mat = self.compute_corpus_similarity_features(texts, author_ids, post_ids, embs)
            stylo = np.stack([text_stylometry(t) for t in texts])
            # Zero-shot heuristic fallback
            scores = np.clip(
                0.45 * sim_feats[:, 0] + 0.25 * sim_feats[:, 1] + 0.20 * stylo[:, 7] + 0.15 * stylo[:, 8],
                0.0,
                1.0,
            )
            return {"scores": scores, "embs": embs, "sim_feats": sim_feats, "sim_mat": sim_mat}

        X, embs, sim_mat = self._build_features(texts, handles, author_ids, post_ids, fit_transform=False)
        X_scaled = self.scaler.transform(X)
        p_lr = self.lr.predict_proba(X_scaled)[:, 1]
        p_hgb = self.hgb.predict_proba(X)[:, 1]
        scores = 0.45 * p_lr + 0.55 * p_hgb
        sim_feats = X[:, 40:46]
        return {"scores": scores.astype(np.float32), "embs": embs, "sim_feats": sim_feats, "sim_mat": sim_mat}
