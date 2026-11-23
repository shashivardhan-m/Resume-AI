"""
ATS Engine integrating classical TF-IDF and Cosine Similarity from src/
Provides mathematical keyword match percentage and key term overlap.
"""

import sys
import os
from typing import Dict, Any, List

# Add parent directory so src.* is accessible
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocess import TextPreprocessor
from src.vectorize import ResumeVectorizer
from src.similarity import SimilarityCalculator


class ATSEngine:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = ResumeVectorizer(max_features=5000, ngram_range=(1, 2))
        self.calculator = SimilarityCalculator()

    def compute_ats_match(self, resume_text: str, job_description: str) -> Dict[str, Any]:
        """
        Computes the TF-IDF Cosine similarity between resume and job description,
        plus extracted top matched terms.
        """
        if not resume_text or not job_description:
            return {
                "ats_percentage": 0.0,
                "matched_terms": [],
                "raw_cosine": 0.0
            }

        try:
            # Preprocess
            clean_job = self.preprocessor.preprocess(job_description)
            clean_resume = self.preprocessor.preprocess(resume_text)

            if not clean_job.strip() or not clean_resume.strip():
                return {
                    "ats_percentage": 0.0,
                    "matched_terms": [],
                    "raw_cosine": 0.0
                }

            docs = [clean_job, clean_resume]
            matrix = self.vectorizer.fit_transform(docs)
            feature_names = self.vectorizer.get_feature_names()

            job_vec = matrix[0]
            res_vec = matrix[1]

            raw_sim = self.calculator.cosine_similarity_score(job_vec, res_vec)
            # Scale cosine similarity (which is typically 0.1 - 0.6 on resumes) to a friendly 0-100%
            # A raw cosine of ~0.35+ is generally high for TF-IDF across full resumes
            ats_pct = min(100.0, round(raw_sim * 160.0, 1))

            # Find matching terms (both have non-zero TF-IDF)
            matched_terms = []
            if hasattr(job_vec, "toarray"):
                j_arr = job_vec.toarray()[0]
                r_arr = res_vec.toarray()[0]
            else:
                j_arr = job_vec[0] if len(job_vec.shape) > 1 else job_vec
                r_arr = res_vec[0] if len(res_vec.shape) > 1 else res_vec

            for idx, fname in enumerate(feature_names):
                if j_arr[idx] > 0 and r_arr[idx] > 0:
                    weight = float(j_arr[idx] * r_arr[idx])
                    matched_terms.append((fname, weight))

            matched_terms.sort(key=lambda x: x[1], reverse=True)
            top_matched = [term for term, _ in matched_terms[:15]]

            return {
                "ats_percentage": ats_pct,
                "matched_terms": top_matched,
                "raw_cosine": round(float(raw_sim), 4)
            }
        except Exception as e:
            return {
                "ats_percentage": 0.0,
                "matched_terms": [],
                "raw_cosine": 0.0,
                "error": str(e)
            }


ats_engine = ATSEngine()
