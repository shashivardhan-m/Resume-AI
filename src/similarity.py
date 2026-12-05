import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple, Union
import pandas as pd

class SimilarityCalculator:
    """Calculate similarity between documents using various methods."""
    
    @staticmethod
    def cosine_similarity_matrix(tfidf_matrix: np.ndarray) -> np.ndarray:
        """
        Calculate cosine similarity matrix for all document pairs.
        
        Args:
            tfidf_matrix (numpy.ndarray): TF-IDF matrix where rows are documents
            
        Returns:
            numpy.ndarray: Similarity matrix (n x n)
        """
        return cosine_similarity(tfidf_matrix)
    
    @staticmethod
    def cosine_similarity_score(doc1_vector: np.ndarray, 
                              doc2_vector: np.ndarray) -> float:
        """
        Calculate cosine similarity between two document vectors.
        
        Args:
            doc1_vector (numpy.ndarray): First document vector
            doc2_vector (numpy.ndarray): Second document vector
            
        Returns:
            float: Cosine similarity score (0-1)
        """
        # Ensure vectors are 2D for sklearn compatibility
        if len(doc1_vector.shape) == 1:
            doc1_vector = doc1_vector.reshape(1, -1)
        if len(doc2_vector.shape) == 1:
            doc2_vector = doc2_vector.reshape(1, -1)
            
        similarity = cosine_similarity(doc1_vector, doc2_vector)
        return float(similarity[0][0])
    
    @staticmethod
    def batch_similarity_scores(job_desc_vector: np.ndarray, 
                              resume_vectors: np.ndarray) -> np.ndarray:
        """
        Calculate similarity scores between job description and multiple resumes.
        
        Args:
            job_desc_vector (numpy.ndarray): Job description vector
            resume_vectors (numpy.ndarray): Matrix of resume vectors
            
        Returns:
            numpy.ndarray: Array of similarity scores
        """
        # Ensure job_desc_vector is 2D
        if len(job_desc_vector.shape) == 1:
            job_desc_vector = job_desc_vector.reshape(1, -1)
            
        similarities = cosine_similarity(job_desc_vector, resume_vectors)
        return similarities[0]  # Return 1D array
    
    @staticmethod
    def rank_by_similarity(similarity_scores: np.ndarray, 
                          resume_names: List[str] = None) -> List[Tuple[str, float]]:
        """
        Rank documents by similarity scores.
        
        Args:
            similarity_scores (numpy.ndarray): Array of similarity scores
            resume_names (list): Optional list of document names
            
        Returns:
            list: List of (name, score) tuples sorted by score descending
        """
        if resume_names is None:
            resume_names = [f"Document_{i}" for i in range(len(similarity_scores))]
        
        if len(similarity_scores) != len(resume_names):
            raise ValueError("Length of scores and names must match")
        
        # Create list of (name, score) tuples
        ranked_pairs = list(zip(resume_names, similarity_scores))
        
        # Sort by score in descending order
        ranked_pairs.sort(key=lambda x: x[1], reverse=True)
        
        return ranked_pairs
    
    @staticmethod
    def get_top_n_matches(similarity_scores: np.ndarray,
                         resume_names: List[str] = None,
                         top_n: int = 10) -> List[Tuple[str, float]]:
        """
        Get top N most similar documents.
        
        Args:
            similarity_scores (numpy.ndarray): Array of similarity scores
            resume_names (list): Optional list of document names
            top_n (int): Number of top matches to return
            
        Returns:
            list: List of top N (name, score) tuples
        """
        ranked = SimilarityCalculator.rank_by_similarity(similarity_scores, resume_names)
        return ranked[:top_n]
    
    @staticmethod
    def similarity_threshold_filter(similarity_scores: np.ndarray,
                                  resume_names: List[str] = None,
                                  threshold: float = 0.3) -> List[Tuple[str, float]]:
        """
        Filter documents by similarity threshold.
        
        Args:
            similarity_scores (numpy.ndarray): Array of similarity scores
            resume_names (list): Optional list of document names
            threshold (float): Minimum similarity score threshold
            
        Returns:
            list: List of (name, score) tuples above threshold
        """
        if resume_names is None:
            resume_names = [f"Document_{i}" for i in range(len(similarity_scores))]
        
        filtered_pairs = []
        for name, score in zip(resume_names, similarity_scores):
            if score >= threshold:
                filtered_pairs.append((name, score))
        
        # Sort by score descending
        filtered_pairs.sort(key=lambda x: x[1], reverse=True)
        return filtered_pairs

class AdvancedSimilarity:
    """Advanced similarity calculation methods."""
    
    @staticmethod
    def weighted_similarity(tfidf_matrix: np.ndarray,
                          weights: np.ndarray = None) -> np.ndarray:
        """
        Calculate weighted cosine similarity.
        
        Args:
            tfidf_matrix (numpy.ndarray): TF-IDF matrix
            weights (numpy.ndarray): Optional weights for features
            
        Returns:
            numpy.ndarray: Weighted similarity matrix
        """
        if weights is not None:
            # Apply weights to TF-IDF matrix
            weighted_matrix = tfidf_matrix * weights
        else:
            weighted_matrix = tfidf_matrix
            
        return cosine_similarity(weighted_matrix)
    
    @staticmethod
    def skill_weighted_similarity(job_desc_vector: np.ndarray,
                                resume_vectors: np.ndarray,
                                skill_weights: dict,
                                feature_names: List[str]) -> np.ndarray:
        """
        Calculate similarity with custom skill weights.
        
        Args:
            job_desc_vector (numpy.ndarray): Job description vector
            resume_vectors (numpy.ndarray): Resume vectors matrix
            skill_weights (dict): Dictionary of skill weights {skill: weight}
            feature_names (list): List of feature names
            
        Returns:
            numpy.ndarray: Weighted similarity scores
        """
        # Create weight vector
        weight_vector = np.ones(len(feature_names))
        
        for i, feature in enumerate(feature_names):
            for skill, weight in skill_weights.items():
                if skill.lower() in feature.lower():
                    weight_vector[i] = weight
                    break
        
        # Apply weights
        weighted_job_desc = job_desc_vector * weight_vector
        weighted_resumes = resume_vectors * weight_vector
        
        # Calculate similarities
        return SimilarityCalculator.batch_similarity_scores(weighted_job_desc, weighted_resumes)

# Convenience functions
def calculate_similarity(tfidf_matrix: np.ndarray) -> np.ndarray:
    """
    Convenience function to calculate cosine similarity matrix.
    
    Args:
        tfidf_matrix (numpy.ndarray): TF-IDF matrix
        
    Returns:
        numpy.ndarray: Similarity matrix
    """
    return SimilarityCalculator.cosine_similarity_matrix(tfidf_matrix)

def rank_resumes_by_similarity(job_desc_vector: np.ndarray,
                             resume_vectors: np.ndarray,
                             resume_names: List[str] = None) -> List[Tuple[str, float]]:
    """
    Convenience function to rank resumes by similarity to job description.
    
    Args:
        job_desc_vector (numpy.ndarray): Job description vector
        resume_vectors (numpy.ndarray): Resume vectors matrix
        resume_names (list): Optional list of resume names
        
    Returns:
        list: Ranked list of (name, score) tuples
    """
    scores = SimilarityCalculator.batch_similarity_scores(job_desc_vector, resume_vectors)
    return SimilarityCalculator.rank_by_similarity(scores, resume_names)

def get_top_matches(job_desc_vector: np.ndarray,
                   resume_vectors: np.ndarray,
                   resume_names: List[str] = None,
                   top_n: int = 10) -> List[Tuple[str, float]]:
    """
    Get top N matching resumes.
    
    Args:
        job_desc_vector (numpy.ndarray): Job description vector
        resume_vectors (numpy.ndarray): Resume vectors matrix
        resume_names (list): Optional list of resume names
        top_n (int): Number of top matches
        
    Returns:
        list: Top N (name, score) tuples
    """
    scores = SimilarityCalculator.batch_similarity_scores(job_desc_vector, resume_vectors)
    return SimilarityCalculator.get_top_n_matches(scores, resume_names, top_n)