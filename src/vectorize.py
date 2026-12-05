import warnings
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Tuple, Callable, Optional

from src.preprocess import technical_tokenizer


class ResumeVectorizer:
    """TF-IDF vectorization for resume screening system.

    Uses a technical-aware tokenizer so that skills such as ``C++``, ``C#``,
    ``.NET``, ``Node.js`` and ``CI/CD`` are preserved as single tokens instead
    of being shredded by the default ``\\b[a-zA-Z]{2,}\\b`` pattern.
    """

    def __init__(
        self,
        max_features: int = 10000,
        ngram_range: Tuple[int, int] = (1, 2),
        tokenizer: Optional[Callable[[str], List[str]]] = None,
    ):
        """
        Initialize the vectorizer with TF-IDF parameters.

        Args:
            max_features (int): Maximum number of features to extract.
            ngram_range (tuple): Range of n-grams to consider (min_n, max_n).
            tokenizer (callable): Optional custom tokenizer. Defaults to the
                technical-aware tokenizer shared with the preprocessor.
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.tokenizer = tokenizer or technical_tokenizer
        # ``token_pattern`` must be None when a custom ``tokenizer`` is supplied;
        # this also avoids the deprecated ``get_feature_names`` code path.
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words="english",
            lowercase=True,
            strip_accents="unicode",
            tokenizer=self.tokenizer,
            token_pattern=None,
        )
        self.is_fitted = False
        self.feature_names = None

    def fit(self, documents: List[str]):
        """Fit the vectorizer on a list of documents."""
        if not documents:
            raise ValueError("Documents list cannot be empty")

        valid_documents = [doc for doc in documents if doc and len(doc.strip()) > 0]
        if not valid_documents:
            raise ValueError("No valid documents found for fitting")

        self.vectorizer.fit(valid_documents)
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.is_fitted = True

    def transform(self, documents: List[str]) -> np.ndarray:
        """Transform documents to a dense TF-IDF matrix."""
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before transformation")

        processed_docs = []
        for doc in documents:
            if doc and len(doc.strip()) > 0:
                processed_docs.append(doc)
            else:
                processed_docs.append("empty document")

        return self.vectorizer.transform(processed_docs).toarray()

    def fit_transform(self, documents: List[str]) -> np.ndarray:
        """Fit and transform documents in one step."""
        if not documents:
            raise ValueError("Documents list cannot be empty")

        valid_documents = [doc for doc in documents if doc and len(doc.strip()) > 0]
        if not valid_documents:
            raise ValueError("No valid documents found")

        tfidf_matrix = self.vectorizer.fit_transform(valid_documents).toarray()
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.is_fitted = True
        return tfidf_matrix

    def get_feature_names_out(self) -> List[str]:
        """Return the vocabulary (supported scikit-learn API name)."""
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted first")
        return self.feature_names.tolist()

    def get_feature_names(self) -> List[str]:
        """Deprecated alias kept for backwards compatibility.

        ``TfidfVectorizer.get_feature_names`` was removed in scikit-learn 1.2;
        use :meth:`get_feature_names_out` instead.
        """
        warnings.warn(
            "get_feature_names() is deprecated; use get_feature_names_out() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.get_feature_names_out()

    def get_feature_importance(self, tfidf_vector: np.ndarray, top_n: int = 10) -> List[Tuple[str, float]]:
        """Get the most important features for a given TF-IDF vector."""
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted first")

        if len(tfidf_vector.shape) == 2:
            tfidf_vector = tfidf_vector[0]

        non_zero_indices = np.nonzero(tfidf_vector)[0]
        feature_importance = []
        for idx in non_zero_indices:
            if idx < len(self.feature_names):
                feature_importance.append((self.feature_names[idx], float(tfidf_vector[idx])))

        feature_importance.sort(key=lambda x: x[1], reverse=True)
        return feature_importance[:top_n]

    def get_similarity_matrix(self, tfidf_matrix: np.ndarray) -> np.ndarray:
        """Calculate cosine similarity matrix for all document pairs."""
        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(tfidf_matrix)

    def get_vocabulary_stats(self) -> dict:
        """Get statistics about the vocabulary."""
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted first")

        return {
            "vocabulary_size": len(self.feature_names),
            "max_features": self.max_features,
            "ngram_range": self.ngram_range,
        }


# Convenience functions
def create_vectorizer(max_features: int = 10000, ngram_range: Tuple[int, int] = (1, 2)) -> ResumeVectorizer:
    """Factory function to create a ResumeVectorizer instance."""
    return ResumeVectorizer(max_features=max_features, ngram_range=ngram_range)


def vectorize_documents(
    documents: List[str],
    max_features: int = 10000,
    ngram_range: Tuple[int, int] = (1, 2),
) -> Tuple[np.ndarray, ResumeVectorizer]:
    """Convenience function to vectorize documents."""
    vectorizer = create_vectorizer(max_features, ngram_range)
    tfidf_matrix = vectorizer.fit_transform(documents)
    return tfidf_matrix, vectorizer