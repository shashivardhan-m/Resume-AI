"""
ATS Engine integrating classical TF-IDF and Cosine Similarity from src/.
Provides an explainable keyword-match percentage and key term overlap.

Scoring is intentionally simple and documented:

    ats_percentage = cosine_similarity(resume, job_description) * 100

Cosine similarity is already bounded to [0, 1] for non-negative TF-IDF
vectors, so multiplying by 100 yields a 0-100 percentage with no arbitrary
scaling factor. This is a *textual overlap heuristic*, not a real ATS score.
"""

import sys
import os
import logging
from typing import Dict, Any

# Add parent directory so src.* is accessible
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocess import TextPreprocessor
from src.vectorize import ResumeVectorizer
from src.similarity import SimilarityCalculator

logger = logging.getLogger(__name__)

SCORING_METHOD = "tfidf_cosine_percentage"


class ATSEngine:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = ResumeVectorizer(max_features=5000, ngram_range=(1, 2))
        self.calculator = SimilarityCalculator()

    def compute_ats_match(self, resume_text: str, job_description: str) -> Dict[str, Any]:
        """
        Compute the TF-IDF cosine similarity between resume and job description
        plus the top matched terms.

        Returns a dict with ``ats_percentage`` (0-100), ``matched_terms``,
        ``raw_cosine`` and ``scoring_method``.
        """
        empty = {
            "ats_percentage": 0.0,
            "matched_terms": [],
            "raw_cosine": 0.0,
            "scoring_method": SCORING_METHOD,
        }

        if not resume_text or not job_description:
            return empty

        try:
            clean_job = self.preprocessor.preprocess(job_description)
            clean_resume = self.preprocessor.preprocess(resume_text)

            if not clean_job.strip() or not clean_resume.strip():
                return empty

            docs = [clean_job, clean_resume]
            matrix = self.vectorizer.fit_transform(docs)
            feature_names = self.vectorizer.get_feature_names_out()

            job_vec = matrix[0]
            res_vec = matrix[1]

            raw_sim = float(self.calculator.cosine_similarity_score(job_vec, res_vec))
            # Cosine similarity is in [0, 1] for TF-IDF vectors; clamp for safety.
            raw_sim = min(1.0, max(0.0, raw_sim))
            ats_pct = round(raw_sim * 100.0, 1)

            j_arr = job_vec
            r_arr = res_vec

            matched_terms = []
            for idx, fname in enumerate(feature_names):
                j_val = float(j_arr[idx])
                r_val = float(r_arr[idx])
                if j_val > 0 and r_val > 0:
                    matched_terms.append((fname, j_val * r_val))

            matched_terms.sort(key=lambda x: x[1], reverse=True)
            top_matched = [term for term, _ in matched_terms[:15]]

            return {
                "ats_percentage": ats_pct,
                "matched_terms": top_matched,
                "raw_cosine": round(raw_sim, 4),
                "scoring_method": SCORING_METHOD,
            }
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("ATS computation failed: %s", type(e).__name__)
            empty["error"] = type(e).__name__
            return empty


ats_engine = ATSEngine()