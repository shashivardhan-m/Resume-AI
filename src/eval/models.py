"""Three matchers compared under identical conditions:

- tfidf:   corpus-level TF-IDF cosine (fit on the TRAIN split only)
- semantic: Sentence-Transformer cosine (zero-shot, pretrained)
- hybrid:  the production backend hybrid_matcher (TF-IDF + skills + semantic + experience)
"""

import os
import sys
from typing import Dict, List

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


class TFIDFRanker:
    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        self._cos = cosine_similarity
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)

    def fit(self, texts: List[str]) -> "TFIDFRanker":
        self.vectorizer.fit(texts)
        return self

    def _vec(self, text: str):
        return self.vectorizer.transform([text])

    def score(self, jd_text: str, resume_text: str) -> float:
        return float(self._cos(self._vec(jd_text), self._vec(resume_text))[0, 0])


class SemanticRanker:
    name = "semantic"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def score(self, jd_text: str, resume_text: str) -> float:
        emb = self.model.encode([jd_text, resume_text], normalize_embeddings=True)
        return float(np.dot(emb[0], emb[1]))


class HybridRanker:
    name = "hybrid"

    def __init__(self):
        from backend.hybrid_matcher import HybridMatcher, HybridConfig
        self.matcher = HybridMatcher(HybridConfig())

    def score(self, jd_text: str, resume_text: str) -> float:
        return float(self.matcher.match(resume_text, jd_text)["overall_job_match"])


def build_rankers(include_hybrid: bool = True) -> Dict[str, object]:
    rankers: Dict[str, object] = {
        "tfidf": TFIDFRanker(),
        "semantic": SemanticRanker(),
    }
    if include_hybrid:
        rankers["hybrid"] = HybridRanker()
    return rankers