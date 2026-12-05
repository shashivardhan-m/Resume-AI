import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from datetime import datetime

@dataclass
class RankedCandidate:
    """Data class to represent a ranked candidate."""
    name: str
    similarity_score: float
    rank: int
    match_percentage: float
    key_skills_matched: List[str] = None
    experience_relevance: float = 0.0

class ResumeRanker:
    """Rank resumes based on similarity scores and additional criteria."""
    
    def __init__(self, threshold: float = 0.0):
        """
        Initialize the ranker.
        
        Args:
            threshold (float): Minimum similarity score threshold for consideration
        """
        self.threshold = threshold
        self.ranked_candidates = []
    
    def rank_candidates(self, 
                       similarity_scores: np.ndarray,
                       candidate_names: List[str],
                       feature_names: List[str] = None,
                       job_desc_vector: np.ndarray = None,
                       candidate_vectors: np.ndarray = None) -> List[RankedCandidate]:
        """
        Rank candidates based on similarity scores.
        
        Args:
            similarity_scores (numpy.ndarray): Array of similarity scores
            candidate_names (list): List of candidate names
            feature_names (list): Optional list of feature names for skill matching
            job_desc_vector (numpy.ndarray): Optional job description vector for skill analysis
            candidate_vectors (numpy.ndarray): Optional candidate vectors for skill matching
            
        Returns:
            list: List of RankedCandidate objects
        """
        if len(similarity_scores) != len(candidate_names):
            raise ValueError("Length of scores and names must match")
        
        # Filter by threshold
        valid_indices = np.where(similarity_scores >= self.threshold)[0]
        
        if len(valid_indices) == 0:
            return []
        
        valid_scores = similarity_scores[valid_indices]
        valid_names = [candidate_names[i] for i in valid_indices]
        valid_vectors = candidate_vectors[valid_indices] if candidate_vectors is not None else None
        
        # Create candidate objects
        candidates = []
        for i, (name, score) in enumerate(zip(valid_names, valid_scores)):
            candidate = RankedCandidate(
                name=name,
                similarity_score=float(score),
                rank=i + 1,
                match_percentage=float(score * 100)
            )
            
            # Add skill matching information if available
            if feature_names is not None and job_desc_vector is not None:
                candidate_vector = valid_vectors[i] if valid_vectors is not None else None
                candidate.key_skills_matched = self._extract_matched_skills(
                    job_desc_vector, feature_names, candidate_vector
                )
            
            candidates.append(candidate)
        
        # Sort by similarity score (descending)
        candidates.sort(key=lambda x: x.similarity_score, reverse=True)
        
        # Update ranks
        for i, candidate in enumerate(candidates):
            candidate.rank = i + 1
        
        self.ranked_candidates = candidates
        return candidates
    
    def _extract_matched_skills(self, job_desc_vector: np.ndarray, 
                              feature_names: List[str],
                              candidate_vector: np.ndarray = None) -> List[str]:
        """
        Extract skills that match between job description and candidate.
        
        Args:
            job_desc_vector (numpy.ndarray): Job description vector
            feature_names (list): List of feature names
            candidate_vector (numpy.ndarray): Optional candidate vector
            
        Returns:
            list: List of matched skills
        """
        # Get non-zero features from job description
        job_features = set()
        for i, value in enumerate(job_desc_vector):
            if value > 0 and i < len(feature_names):
                job_features.add(feature_names[i])
        
        if candidate_vector is not None:
            # Find intersection with candidate features
            matched_skills = []
            for i, value in enumerate(candidate_vector):
                if value > 0 and i < len(feature_names):
                    feature = feature_names[i]
                    if feature in job_features:
                        matched_skills.append(feature)
            return matched_skills
            
        # If no candidate vector, return top job features (fallback)
        return list(job_features)[:10]
    
    def get_top_candidates(self, n: int = 10) -> List[RankedCandidate]:
        """
        Get top N candidates.
        
        Args:
            n (int): Number of top candidates to return
            
        Returns:
            list: List of top N RankedCandidate objects
        """
        return self.ranked_candidates[:n]
    
    def get_candidates_above_threshold(self, threshold: float = 0.5) -> List[RankedCandidate]:
        """
        Get candidates above a specific threshold.
        
        Args:
            threshold (float): Minimum similarity threshold
            
        Returns:
            list: List of candidates above threshold
        """
        return [c for c in self.ranked_candidates if c.similarity_score >= threshold]
    
    def get_statistics(self) -> Dict:
        """
        Get ranking statistics.
        
        Returns:
            dict: Dictionary with ranking statistics
        """
        if not self.ranked_candidates:
            return {
                'total_candidates': 0,
                'qualified_candidates': 0,
                'average_score': 0.0,
                'max_score': 0.0,
                'min_score': 0.0
            }
        
        scores = [c.similarity_score for c in self.ranked_candidates]
        
        return {
            'total_candidates': len(self.ranked_candidates),
            'qualified_candidates': len([c for c in self.ranked_candidates if c.similarity_score >= 0.3]),
            'average_score': float(np.mean(scores)),
            'max_score': float(np.max(scores)),
            'min_score': float(np.min(scores)),
            'median_score': float(np.median(scores))
        }
    
    def export_to_dataframe(self) -> pd.DataFrame:
        """
        Export ranked candidates to pandas DataFrame.
        
        Returns:
            pandas.DataFrame: DataFrame with candidate information
        """
        if not self.ranked_candidates:
            return pd.DataFrame()
        
        data = []
        for candidate in self.ranked_candidates:
            row = {
                'Rank': candidate.rank,
                'Candidate': candidate.name,
                'Similarity_Score': candidate.similarity_score,
                'Match_Percentage': candidate.match_percentage,
                'Experience_Relevance': candidate.experience_relevance
            }
            if candidate.key_skills_matched:
                row['Key_Skills_Matched'] = ', '.join(candidate.key_skills_matched)
            data.append(row)
        
        return pd.DataFrame(data)

class AdvancedRanker(ResumeRanker):
    """Advanced ranking with multiple criteria."""
    
    def __init__(self, threshold: float = 0.0, weights: Dict[str, float] = None):
        """
        Initialize advanced ranker with custom weights.
        
        Args:
            threshold (float): Minimum similarity threshold
            weights (dict): Weights for different ranking criteria
        """
        super().__init__(threshold)
        self.weights = weights or {
            'similarity': 0.7,
            'experience': 0.2,
            'skills': 0.1
        }
    
    def rank_with_multiple_criteria(self,
                                  similarity_scores: np.ndarray,
                                  candidate_names: List[str],
                                  experience_scores: np.ndarray = None,
                                  skill_scores: np.ndarray = None) -> List[RankedCandidate]:
        """
        Rank candidates using multiple criteria.
        
        Args:
            similarity_scores (numpy.ndarray): Base similarity scores
            candidate_names (list): Candidate names
            experience_scores (numpy.ndarray): Optional experience relevance scores
            skill_scores (numpy.ndarray): Optional skill matching scores
            
        Returns:
            list: List of ranked candidates
        """
        # Normalize scores to 0-1 range
        norm_similarity = self._normalize_scores(similarity_scores)
        
        if experience_scores is not None:
            norm_experience = self._normalize_scores(experience_scores)
        else:
            norm_experience = np.zeros_like(similarity_scores)
        
        if skill_scores is not None:
            norm_skills = self._normalize_scores(skill_scores)
        else:
            norm_skills = np.zeros_like(similarity_scores)
        
        # Calculate weighted composite score
        composite_scores = (
            self.weights['similarity'] * norm_similarity +
            self.weights['experience'] * norm_experience +
            self.weights['skills'] * norm_skills
        )
        
        return self.rank_candidates(composite_scores, candidate_names)
    
    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """Normalize scores to 0-1 range."""
        if len(scores) == 0:
            return np.array([])
        
        min_score = np.min(scores)
        max_score = np.max(scores)
        
        if max_score == min_score:
            return np.ones_like(scores)
        
        return (scores - min_score) / (max_score - min_score)

# Convenience functions
def rank_and_format_results(similarity_scores: np.ndarray,
                          candidate_names: List[str],
                          top_n: int = 10,
                          threshold: float = 0.0) -> Dict:
    """
    Convenience function to rank candidates and format results.
    
    Args:
        similarity_scores (numpy.ndarray): Similarity scores
        candidate_names (list): Candidate names
        top_n (int): Number of top candidates
        threshold (float): Minimum threshold
        
    Returns:
        dict: Formatted results dictionary
    """
    ranker = ResumeRanker(threshold=threshold)
    candidates = ranker.rank_candidates(similarity_scores, candidate_names)
    top_candidates = ranker.get_top_candidates(top_n)
    
    return {
        'ranked_candidates': [
            {
                'rank': c.rank,
                'name': c.name,
                'score': c.similarity_score,
                'percentage': c.match_percentage
            } for c in top_candidates
        ],
        'statistics': ranker.get_statistics(),
        'total_candidates': len(candidates)
    }

def create_ranking_report(similarity_scores: np.ndarray,
                         candidate_names: List[str],
                         output_file: str = None) -> str:
    """
    Create a formatted ranking report.
    
    Args:
        similarity_scores (numpy.ndarray): Similarity scores
        candidate_names (list): Candidate names
        output_file (str): Optional output file path
        
    Returns:
        str: Formatted report string
    """
    results = rank_and_format_results(similarity_scores, candidate_names)
    
    report = []
    report.append("RESUME SCREENING RESULTS")
    report.append("=" * 50)
    report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Total candidates processed: {results['total_candidates']}")
    report.append("")
    
    stats = results['statistics']
    report.append("STATISTICS:")
    report.append(f"  Average match score: {stats['average_score']:.3f}")
    report.append(f"  Best match score: {stats['max_score']:.3f}")
    report.append(f"  Qualified candidates: {stats['qualified_candidates']}")
    report.append("")
    
    report.append("TOP CANDIDATES:")
    report.append("-" * 30)
    for candidate in results['ranked_candidates']:
        report.append(f"{candidate['rank']:2d}. {candidate['name']:<30} "
                     f"({candidate['percentage']:5.1f}%)")
    
    report_str = "\n".join(report)
    
    if output_file:
        with open(output_file, 'w') as f:
            f.write(report_str)
    
    return report_str