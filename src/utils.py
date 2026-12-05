"""
Utility functions for the Resume Screening AI project.
"""

import os
import pandas as pd
from typing import List, Dict, Tuple
import pickle
from pathlib import Path


def save_model(model, filepath: str):
    """
    Save a trained model to disk.
    
    Args:
        model: Trained model to save
        filepath (str): Path to save the model
    """
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)


def load_model(filepath: str):
    """
    Load a trained model from disk.
    
    Args:
        filepath (str): Path to the saved model
        
    Returns:
        Loaded model
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def export_results_to_csv(results: List[Dict], filepath: str):
    """
    Export screening results to CSV file.
    
    Args:
        results (list): List of candidate results
        filepath (str): Path to save the CSV
    """
    df = pd.DataFrame(results)
    df.to_csv(filepath, index=False)


def validate_file_path(filepath: str) -> bool:
    """
    Validate if a file path exists and is accessible.
    
    Args:
        filepath (str): Path to validate
        
    Returns:
        bool: True if valid, False otherwise
    """
    return os.path.exists(filepath) and os.path.isfile(filepath)


def get_file_extension(filepath: str) -> str:
    """
    Get the file extension from a path.
    
    Args:
        filepath (str): File path
        
    Returns:
        str: File extension (without the dot)
    """
    return Path(filepath).suffix.lstrip('.')


def create_directory_if_not_exists(directory_path: str):
    """
    Create a directory if it doesn't exist.
    
    Args:
        directory_path (str): Directory path to create
    """
    Path(directory_path).mkdir(parents=True, exist_ok=True)


def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename by removing invalid characters.
    
    Args:
        filename (str): Original filename
        
    Returns:
        str: Sanitized filename
    """
    invalid_chars = '<>:"/\\|?*'
    sanitized = ''.join(c for c in filename if c not in invalid_chars)
    return sanitized.strip()


def format_percentage(value: float, decimal_places: int = 2) -> str:
    """
    Format a decimal value as a percentage string.
    
    Args:
        value (float): Decimal value to format
        decimal_places (int): Number of decimal places
        
    Returns:
        str: Formatted percentage string
    """
    return f"{value * 100:.{decimal_places}f}%"


def calculate_jaccard_similarity(list1: List[str], list2: List[str]) -> float:
    """
    Calculate Jaccard similarity between two lists.
    
    Args:
        list1 (list): First list
        list2 (list): Second list
        
    Returns:
        float: Jaccard similarity score
    """
    set1 = set(list1)
    set2 = set(list2)
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    
    if len(union) == 0:
        return 0.0
    
    return len(intersection) / len(union)


def normalize_scores(scores: List[float]) -> List[float]:
    """
    Normalize a list of scores to 0-1 range.
    
    Args:
        scores (list): List of scores to normalize
        
    Returns:
        list: Normalized scores
    """
    if not scores:
        return []
    
    min_score = min(scores)
    max_score = max(scores)
    
    if max_score == min_score:
        return [1.0 if s == max_score else 0.0 for s in scores]
    
    return [(s - min_score) / (max_score - min_score) for s in scores]