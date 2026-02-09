import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Tuple, Optional
import pandas as pd

class ResumeVectorizer:
    """TF-IDF vectorization for resume screening system."""
    
    def __init__(self, max_features: int = 10000, ngram_range: Tuple[int, int] = (1, 2)):
        """
        Initialize the vectorizer with TF-IDF parameters.
        
        Args:
            max_features (int): Maximum number of features to extract
            ngram_range (tuple): Range of n-grams to consider (min_n, max_n)
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words='english',
            lowercase=True,
            strip_accents='unicode',
            token_pattern=r'(?u)\b[a-zA-Z]{2,}\b'  # Only words with 2+ characters
        )
        self.is_fitted = False
        self.feature_names = None
    
    def fit(self, documents: List[str]):
        """
        Fit the vectorizer on a list of documents.
        
        Args:
            documents (list): List of text documents to fit on
        """
        if not documents:
            raise ValueError("Documents list cannot be empty")
        
        # Filter out empty documents
        valid_documents = [doc for doc in documents if doc and len(doc.strip()) > 0]
        
        if not valid_documents:
            raise ValueError("No valid documents found for fitting")
        
        self.vectorizer.fit(valid_documents)
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.is_fitted = True
    
    def transform(self, documents: List[str]) -> np.ndarray:
        """
        Transform documents to TF-IDF vectors.
        
        Args:
            documents (list): List of documents to transform
            
        Returns:
            numpy.ndarray: TF-IDF matrix
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before transformation")
        
        # Filter out empty documents and replace with placeholder
        processed_docs = []
        for doc in documents:
            if doc and len(doc.strip()) > 0:
                processed_docs.append(doc)
            else:
                processed_docs.append("empty document")
        
        return self.vectorizer.transform(processed_docs).toarray()
    
    def fit_transform(self, documents: List[str]) -> np.ndarray:
        """
        Fit and transform documents in one step.
        
        Args:
            documents (list): List of documents to fit and transform
            
        Returns:
            numpy.ndarray: TF-IDF matrix
        """
        if not documents:
            raise ValueError("Documents list cannot be empty")
        
        # Filter out empty documents
        valid_documents = [doc for doc in documents if doc and len(doc.strip()) > 0]
        
        if not valid_documents:
            raise ValueError("No valid documents found")
        
        tfidf_matrix = self.vectorizer.fit_transform(valid_documents).toarray()
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.is_fitted = True
        return tfidf_matrix
    
    def get_feature_names(self) -> List[str]:
        """
        Get the feature names (vocabulary) used by the vectorizer.
        
        Returns:
            list: List of feature names
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted first")
        return self.feature_names.tolist()
    
    def get_feature_importance(self, tfidf_vector: np.ndarray, top_n: int = 10) -> List[Tuple[str, float]]:
        """
        Get the most important features for a given TF-IDF vector.
        
        Args:
            tfidf_vector (numpy.ndarray): TF-IDF vector
            top_n (int): Number of top features to return
            
        Returns:
            list: List of (feature, importance) tuples
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted first")
        
        if len(tfidf_vector.shape) == 2:
            tfidf_vector = tfidf_vector[0]  # Take first row if 2D
        
        # Get non-zero features and their importance
        non_zero_indices = np.nonzero(tfidf_vector)[0]
        feature_importance = []
        
        for idx in non_zero_indices:
            if idx < len(self.feature_names):
                feature_importance.append((self.feature_names[idx], tfidf_vector[idx]))
        
        # Sort by importance and return top N
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        return feature_importance[:top_n]
    
    def get_similarity_matrix(self, tfidf_matrix: np.ndarray) -> np.ndarray:
        """
        Calculate cosine similarity matrix for all document pairs.
        
        Args:
            tfidf_matrix (numpy.ndarray): TF-IDF matrix where rows are documents
            
        Returns:
            numpy.ndarray: Similarity matrix
        """
        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(tfidf_matrix)
    
    def get_vocabulary_stats(self) -> dict:
        """
        Get statistics about the vocabulary.
        
        Returns:
            dict: Dictionary with vocabulary statistics
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted first")
        
        return {
            'vocabulary_size': len(self.feature_names),
            'max_features': self.max_features,
            'ngram_range': self.ngram_range
        }

# Convenience functions
def create_vectorizer(max_features: int = 10000, ngram_range: Tuple[int, int] = (1, 2)) -> ResumeVectorizer:
    """
    Factory function to create a ResumeVectorizer instance.
    
    Args:
        max_features (int): Maximum number of features
        ngram_range (tuple): N-gram range
        
    Returns:
        ResumeVectorizer: Configured vectorizer instance
    """
    return ResumeVectorizer(max_features=max_features, ngram_range=ngram_range)

def vectorize_documents(documents: List[str], 
                       max_features: int = 10000, 
                       ngram_range: Tuple[int, int] = (1, 2)) -> Tuple[np.ndarray, ResumeVectorizer]:
    """
    Convenience function to vectorize documents.
    
    Args:
        documents (list): List of documents to vectorize
        max_features (int): Maximum features for vectorizer
        ngram_range (tuple): N-gram range
        
    Returns:
        tuple: (TF-IDF matrix, fitted vectorizer)
    """
    vectorizer = create_vectorizer(max_features, ngram_range)
    tfidf_matrix = vectorizer.fit_transform(documents)
    return tfidf_matrix, vectorizer