import os
import sys
import argparse
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path

# Add src directory to Python path
src_path = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, src_path)

from src.preprocessing import TextPreprocessor
from src.vectorization import ResumeVectorizer
from src.similarity import SimilarityCalculator
from src.ranking import ResumeRanker, create_ranking_report
from src.pdf_parser import PDFParser

class ResumeScreeningSystem:
    """Main resume screening system that integrates all components."""
    
    def __init__(self, max_features: int = 10000, ngram_range: Tuple[int, int] = (1, 2)):
        """
        Initialize the resume screening system.
        
        Args:
            max_features (int): Maximum number of features for TF-IDF
            ngram_range (tuple): N-gram range for vectorization
        """
        self.preprocessor = TextPreprocessor()
        self.vectorizer = ResumeVectorizer(max_features=max_features, ngram_range=ngram_range)
        self.similarity_calculator = SimilarityCalculator()
        self.ranker = ResumeRanker(threshold=0.0)
        
        self.job_description = None
        self.resumes = []
        self.resume_names = []
        self.preprocessed_texts = []
        self.tfidf_matrix = None
        self.job_desc_vector = None
        self.resume_vectors = None
        self.similarity_scores = None
        self.ranked_results = []
    
    def load_job_description(self, job_desc_text: str):
        """
        Load and preprocess job description.
        
        Args:
            job_desc_text (str): Job description text
        """
        if not job_desc_text or not job_desc_text.strip():
            raise ValueError("Job description cannot be empty")
        
        self.job_description = job_desc_text
        print("✓ Job description loaded successfully")
    
    def load_resumes_from_texts(self, resume_texts: List[str], resume_names: List[str] = None):
        """
        Load resumes from text list.
        
        Args:
            resume_texts (list): List of resume texts
            resume_names (list): Optional list of resume names
        """
        if not resume_texts:
            raise ValueError("Resume texts list cannot be empty")
        
        if resume_names and len(resume_names) != len(resume_texts):
            raise ValueError("Number of names must match number of resumes")
        
        self.resumes = resume_texts
        self.resume_names = resume_names or [f"Resume_{i+1}" for i in range(len(resume_texts))]
        print(f"✓ Loaded {len(self.resumes)} resumes")
    
    def load_resumes_from_files(self, file_paths: List[str]):
        """
        Load resumes from files (PDF or text).
        
        Args:
            file_paths (list): List of file paths
        """
        resume_texts = []
        resume_names = []
        pdf_parser = PDFParser()
        
        for file_path in file_paths:
            try:
                content = ""
                if file_path.lower().endswith('.pdf'):
                    content = pdf_parser.extract_text(file_path)
                else:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                
                if content and content.strip():
                    resume_texts.append(content)
                    resume_names.append(os.path.basename(file_path))
                else:
                    print(f"Warning: Empty content in file {file_path}")
            except Exception as e:
                print(f"Warning: Could not read file {file_path}: {e}")
                continue
        
        if not resume_texts:
            raise ValueError("No valid resume files could be loaded")
        
        self.load_resumes_from_texts(resume_texts, resume_names)
    
    def preprocess_all_documents(self):
        """Preprocess job description and all resumes."""
        if not self.job_description:
            raise ValueError("Job description must be loaded first")
        
        if not self.resumes:
            raise ValueError("Resumes must be loaded first")
        
        print("Preprocessing documents...")
        
        # Preprocess job description
        processed_job_desc = self.preprocessor.preprocess(self.job_description)
        
        # Preprocess all resumes
        processed_resumes = self.preprocessor.preprocess_batch(self.resumes)
        
        # Combine for vectorization
        all_documents = [processed_job_desc] + processed_resumes
        all_names = ["Job_Description"] + self.resume_names
        
        self.preprocessed_texts = all_documents
        print("✓ Preprocessing completed")
    
    def vectorize_documents(self):
        """Vectorize all preprocessed documents."""
        if not self.preprocessed_texts:
            raise ValueError("Documents must be preprocessed first")
        
        print("Vectorizing documents...")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.preprocessed_texts)
        
        # Separate job description and resume vectors
        self.job_desc_vector = self.tfidf_matrix[0]
        self.resume_vectors = self.tfidf_matrix[1:]
        
        print("✓ Vectorization completed")
        print(f"  Vocabulary size: {len(self.vectorizer.get_feature_names())}")
    
    def calculate_similarities(self):
        """Calculate similarity scores between job description and resumes."""
        if self.job_desc_vector is None or self.resume_vectors is None:
            raise ValueError("Documents must be vectorized first")
        
        print("Calculating similarity scores...")
        self.similarity_scores = self.similarity_calculator.batch_similarity_scores(
            self.job_desc_vector, self.resume_vectors
        )
        print("✓ Similarity calculation completed")
    
    def rank_candidates(self, threshold: float = 0.0):
        """
        Rank candidates based on similarity scores.
        
        Args:
            threshold (float): Minimum similarity threshold
        """
        if self.similarity_scores is None:
            raise ValueError("Similarity scores must be calculated first")
        
        self.ranker = ResumeRanker(threshold=threshold)
        self.ranked_results = self.ranker.rank_candidates(
            self.similarity_scores, 
            self.resume_names,
            self.vectorizer.get_feature_names(),
            self.job_desc_vector,
            candidate_vectors=self.resume_vectors
        )
        
        print(f"✓ Ranked {len(self.ranked_results)} candidates")
    
    def run_complete_pipeline(self, 
                            job_description: str, 
                            resumes: List[str],
                            resume_names: List[str] = None,
                            threshold: float = 0.0) -> List[Dict]:
        """
        Run the complete screening pipeline.
        
        Args:
            job_description (str): Job description text
            resumes (list): List of resume texts
            resume_names (list): Optional list of resume names
            threshold (float): Minimum similarity threshold
            
        Returns:
            list: List of ranked candidate dictionaries
        """
        print("Starting resume screening pipeline...")
        print("=" * 50)
        
        # Load data
        self.load_job_description(job_description)
        self.load_resumes_from_texts(resumes, resume_names)
        
        # Process pipeline
        self.preprocess_all_documents()
        self.vectorize_documents()
        self.calculate_similarities()
        self.rank_candidates(threshold)
        
        print("=" * 50)
        print("Pipeline completed successfully!")
        
        # Return results as dictionaries
        return [
            {
                'rank': candidate.rank,
                'name': candidate.name,
                'similarity_score': candidate.similarity_score,
                'match_percentage': candidate.match_percentage,
                'key_skills_matched': candidate.key_skills_matched
            }
            for candidate in self.ranked_results
        ]
    
    def get_statistics(self) -> Dict:
        """Get screening statistics."""
        return self.ranker.get_statistics()
    
    def export_results(self, output_file: str = None) -> str:
        """
        Export results to file or return as string.
        
        Args:
            output_file (str): Optional output file path
            
        Returns:
            str: Results report
        """
        if not self.ranked_results:
            return "No results to export"
        
        return create_ranking_report(
            self.similarity_scores, 
            self.resume_names, 
            output_file
        )
    
    def get_top_candidates(self, n: int = 10) -> List[Dict]:
        """
        Get top N candidates.
        
        Args:
            n (int): Number of top candidates
            
        Returns:
            list: List of top candidate dictionaries
        """
        top_candidates = self.ranker.get_top_candidates(n)
        return [
            {
                'rank': c.rank,
                'name': c.name,
                'score': c.similarity_score,
                'percentage': c.match_percentage
            }
            for c in top_candidates
        ]

def main():
    """Command line interface for the resume screening system."""
    parser = argparse.ArgumentParser(description='AI Resume Screening System')
    parser.add_argument('--job-desc', '-j', required=True, 
                       help='Path to job description file')
    parser.add_argument('--resumes', '-r', nargs='+', required=True,
                       help='Paths to resume files')
    parser.add_argument('--threshold', '-t', type=float, default=0.0,
                       help='Minimum similarity threshold (default: 0.0)')
    parser.add_argument('--top-n', '-n', type=int, default=10,
                       help='Number of top candidates to show (default: 10)')
    parser.add_argument('--output', '-o', 
                       help='Output file for results')
    
    args = parser.parse_args()
    
    # Read job description
    try:
        with open(args.job_desc, 'r', encoding='utf-8') as f:
            job_description = f.read()
    except Exception as e:
        print(f"Error reading job description file: {e}")
        return
    
    # Initialize system
    screening_system = ResumeScreeningSystem()
    
    try:
        # Run screening
        results = screening_system.run_complete_pipeline(
            job_description=job_description,
            resumes=args.resumes,
            threshold=args.threshold
        )
        
        # Display results
        print("\n" + "="*60)
        print("TOP CANDIDATES")
        print("="*60)
        
        for i, candidate in enumerate(results[:args.top_n]):
            print(f"{candidate['rank']:2d}. {candidate['name']:<30} "
                  f"({candidate['match_percentage']:5.1f}%)")
        
        # Show statistics
        stats = screening_system.get_statistics()
        print(f"\nStatistics:")
        print(f"  Total candidates: {stats['total_candidates']}")
        print(f"  Qualified candidates: {stats['qualified_candidates']}")
        print(f"  Average score: {stats['average_score']:.3f}")
        print(f"  Best match: {stats['max_score']:.3f}")
        
        # Export results if requested
        if args.output:
            screening_system.export_results(args.output)
            print(f"\nResults exported to: {args.output}")
            
    except Exception as e:
        print(f"Error during screening: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())