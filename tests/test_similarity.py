import unittest
import sys
import os
import numpy as np

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.preprocessing import TextPreprocessor
from src.vectorization import ResumeVectorizer
from src.similarity import SimilarityCalculator
from src.ranking import ResumeRanker

class TestPreprocessing(unittest.TestCase):
    """Test text preprocessing module."""
    
    def setUp(self):
        self.preprocessor = TextPreprocessor()
        self.sample_text = "Hello World! This is a test resume with EMAIL@example.com and phone: 123-456-7890"
    
    def test_clean_text(self):
        cleaned = self.preprocessor.clean_text(self.sample_text)
        # Check that email is removed
        self.assertNotIn("email", cleaned)
        # Check that phone is removed
        self.assertNotIn("123", cleaned)
        # Check that text is lowercase
        self.assertEqual(cleaned, cleaned.lower())
    
    def test_tokenize(self):
        tokens = self.preprocessor.tokenize("hello world test")
        self.assertEqual(len(tokens), 3)
        self.assertIn("hello", tokens)
    
    def test_remove_stopwords(self):
        tokens = ["this", "is", "a", "test", "resume"]
        filtered = self.preprocessor.remove_stopwords(tokens)
        self.assertNotIn("this", filtered)
        self.assertNotIn("is", filtered)
        self.assertNotIn("a", filtered)
        self.assertIn("test", filtered)
    
    def test_preprocess(self):
        processed = self.preprocessor.preprocess(self.sample_text)
        self.assertIsInstance(processed, str)
        self.assertTrue(len(processed) > 0)

class TestVectorization(unittest.TestCase):
    """Test vectorization module."""
    
    def setUp(self):
        self.vectorizer = ResumeVectorizer(max_features=100)
        self.documents = [
            "python machine learning data science",
            "java software development web applications",
            "data analysis statistics python programming"
        ]
    
    def test_fit_transform(self):
        matrix = self.vectorizer.fit_transform(self.documents)
        self.assertEqual(matrix.shape[0], 3)  # 3 documents
        # The number of features might be less than max_features if the vocabulary is small
        self.assertLessEqual(matrix.shape[1], 100)  # max_features
        self.assertEqual(matrix.shape[1], len(self.vectorizer.get_feature_names()))
        self.assertTrue(self.vectorizer.is_fitted)
    
    def test_transform(self):
        self.vectorizer.fit(self.documents)
        new_docs = ["python development machine learning"]
        matrix = self.vectorizer.transform(new_docs)
        self.assertEqual(matrix.shape[0], 1)
    
    def test_get_feature_names(self):
        self.vectorizer.fit(self.documents)
        features = self.vectorizer.get_feature_names()
        self.assertIsInstance(features, list)
        self.assertTrue(len(features) > 0)

class TestSimilarity(unittest.TestCase):
    """Test similarity calculation module."""
    
    def setUp(self):
        self.calculator = SimilarityCalculator()
        # Create simple test vectors
        self.doc1 = np.array([1, 0, 1, 0])
        self.doc2 = np.array([1, 1, 0, 0])
        self.doc3 = np.array([0, 0, 1, 1])
    
    def test_cosine_similarity_score(self):
        similarity = self.calculator.cosine_similarity_score(self.doc1, self.doc2)
        self.assertIsInstance(similarity, float)
        self.assertTrue(0 <= similarity <= 1)
    
    def test_batch_similarity_scores(self):
        job_desc = np.array([1, 1, 1, 0])
        resumes = np.array([
            [1, 0, 1, 0],
            [1, 1, 0, 0],
            [0, 0, 1, 1]
        ])
        scores = self.calculator.batch_similarity_scores(job_desc, resumes)
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(0 <= score <= 1 for score in scores))

class TestRanking(unittest.TestCase):
    """Test ranking module."""
    
    def setUp(self):
        self.ranker = ResumeRanker(threshold=0.1)
        self.scores = np.array([0.8, 0.3, 0.9, 0.1, 0.6])
        self.names = ["Alice", "Bob", "Charlie", "David", "Eve"]
    
    def test_rank_candidates(self):
        candidates = self.ranker.rank_candidates(self.scores, self.names)
        self.assertEqual(len(candidates), 5)  # All above threshold
        # Check sorting
        for i in range(len(candidates) - 1):
            self.assertGreaterEqual(candidates[i].similarity_score, 
                                  candidates[i + 1].similarity_score)
    
    def test_get_top_candidates(self):
        candidates = self.ranker.rank_candidates(self.scores, self.names)
        top_3 = self.ranker.get_top_candidates(3)
        self.assertEqual(len(top_3), 3)
        self.assertEqual(top_3[0].name, "Charlie")  # Highest score
    
    def test_threshold_filtering(self):
        ranker_high = ResumeRanker(threshold=0.5)
        candidates = ranker_high.rank_candidates(self.scores, self.names)
        # Only scores >= 0.5 should be included
        self.assertEqual(len(candidates), 3)

    def test_skill_matching(self):
        # Setup
        feature_names = ["python", "java", "sql", "ml"]
        job_desc_vector = np.array([1, 0, 1, 1])  # python, sql, ml
        candidate_vector = np.array([1, 1, 0, 1])  # python, java, ml
        candidate_vectors = np.array([candidate_vector])
        
        scores = np.array([0.8])
        names = ["Candidate"]
        
        candidates = self.ranker.rank_candidates(
            scores, names, feature_names, job_desc_vector, candidate_vectors
        )
        
        self.assertEqual(len(candidates), 1)
        matched = candidates[0].key_skills_matched
        self.assertIn("python", matched)
        self.assertIn("ml", matched)
        self.assertNotIn("sql", matched)  # In job but not in candidate
        self.assertNotIn("java", matched) # In candidate but not in job

class TestIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline."""
    
    def test_complete_pipeline(self):
        # Sample job description and resumes
        job_desc = "python machine learning data science tensorflow experience required"
        resumes = [
            "python developer with machine learning experience and tensorflow knowledge",
            "java developer with web application experience",
            "data scientist specializing in python machine learning and deep learning",
            "sales representative with customer service experience"
        ]
        resume_names = ["Candidate A", "Candidate B", "Candidate C", "Candidate D"]
        
        # Preprocessing
        from src.preprocessing import TextPreprocessor
        preprocessor = TextPreprocessor()
        processed_job = preprocessor.preprocess(job_desc)
        processed_resumes = [preprocessor.preprocess(resume) for resume in resumes]
        
        # Vectorization
        vectorizer = ResumeVectorizer(max_features=50)
        all_docs = [processed_job] + processed_resumes
        tfidf_matrix = vectorizer.fit_transform(all_docs)
        
        # Similarity calculation
        from src.similarity import SimilarityCalculator
        calculator = SimilarityCalculator()
        job_vector = tfidf_matrix[0]
        resume_vectors = tfidf_matrix[1:]
        scores = calculator.batch_similarity_scores(job_vector, resume_vectors)
        
        # Ranking
        ranker = ResumeRanker(threshold=0.0)
        candidates = ranker.rank_candidates(scores, resume_names)
        
        # Validate results
        self.assertEqual(len(candidates), 4)
        self.assertTrue(all(c.similarity_score >= 0 for c in candidates))
        
        # Candidates with ML experience should score higher
        ml_candidates = [c for c in candidates if "Candidate A" in c.name or "Candidate C" in c.name]
        non_ml_candidates = [c for c in candidates if "Candidate B" in c.name or "Candidate D" in c.name]
        
        if ml_candidates and non_ml_candidates:
            avg_ml_score = np.mean([c.similarity_score for c in ml_candidates])
            avg_non_ml_score = np.mean([c.similarity_score for c in non_ml_candidates])
            self.assertGreater(avg_ml_score, avg_non_ml_score)

if __name__ == '__main__':
    unittest.main()