try:
    import PyPDF2
    HAS_PYPDF2 = True
except ImportError:
    HAS_PYPDF2 = False
    PyPDF2 = None

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False
    pdfplumber = None
import os
from typing import List, Optional
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFParser:
    """Parse PDF files to extract text content."""
    
    def __init__(self):
        """Initialize PDF parser."""
        self.supported_methods = ['pdfplumber', 'pypdf2']
    
    def extract_text_pypdf2(self, file_path: str) -> str:
        """
        Extract text using PyPDF2.
        
        Args:
            file_path (str): Path to PDF file
            
        Returns:
            str: Extracted text
        """
        if not HAS_PYPDF2:
            logger.warning("PyPDF2 not available, falling back to pdfplumber")
            return self.extract_text_pdfplumber(file_path)
            
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text += page.extract_text() + "\n"
                
                return text.strip()
        except Exception as e:
            logger.error(f"PyPDF2 extraction failed for {file_path}: {e}")
            return ""
    
    def extract_text_pdfplumber(self, file_path: str) -> str:
        """
        Extract text using pdfplumber (more accurate).
        
        Args:
            file_path (str): Path to PDF file
            
        Returns:
            str: Extracted text
        """
        if not HAS_PDFPLUMBER:
            raise ImportError("pdfplumber is not installed. Please install it with: pip install pdfplumber")
            
        try:
            text = ""
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text.strip()
        except Exception as e:
            logger.error(f"pdfplumber extraction failed for {file_path}: {e}")
            return ""
    
    def extract_text(self, file_path: str, method: str = 'pdfplumber') -> str:
        """
        Extract text from PDF file using specified method.
        
        Args:
            file_path (str): Path to PDF file
            method (str): Extraction method ('pdfplumber' or 'pypdf2')
            
        Returns:
            str: Extracted text
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if not file_path.lower().endswith('.pdf'):
            raise ValueError("File must be a PDF")
        
        if method == 'pdfplumber':
            return self.extract_text_pdfplumber(file_path)
        elif method == 'pypdf2':
            return self.extract_text_pypdf2(file_path)
        else:
            raise ValueError(f"Unsupported method: {method}")
    
    def extract_text_from_multiple(self, 
                                 file_paths: List[str], 
                                 method: str = 'pdfplumber') -> List[str]:
        """
        Extract text from multiple PDF files.
        
        Args:
            file_paths (list): List of PDF file paths
            method (str): Extraction method
            
        Returns:
            list: List of extracted texts
        """
        texts = []
        for file_path in file_paths:
            try:
                text = self.extract_text(file_path, method)
                texts.append(text)
            except Exception as e:
                logger.warning(f"Failed to extract text from {file_path}: {e}")
                texts.append("")  # Add empty string for failed extraction
        return texts
    
    def get_pdf_info(self, file_path: str) -> dict:
        """
        Get basic information about PDF file.
        
        Args:
            file_path (str): Path to PDF file
            
        Returns:
            dict: PDF information
        """
        try:
            info = {
                'file_path': file_path,
                'file_size': os.path.getsize(file_path),
                'page_count': 0,
                'text_length': 0
            }
            
            # Get page count using available library
            try:
                if HAS_PDFPLUMBER:
                    with pdfplumber.open(file_path) as pdf:
                        info['page_count'] = len(pdf.pages)
                elif HAS_PYPDF2:
                    with open(file_path, 'rb') as file:
                        pdf_reader = PyPDF2.PdfReader(file)
                        info['page_count'] = len(pdf_reader.pages)
                else:
                    info['page_count'] = 1  # Default assumption
            except Exception as e:
                logger.warning(f"Could not determine page count: {e}")
                info['page_count'] = 1
            
            # Get text length
            text = self.extract_text(file_path)
            info['text_length'] = len(text)
            info['has_text'] = len(text) > 0
            
            return info
        except Exception as e:
            logger.error(f"Error getting PDF info for {file_path}: {e}")
            return {}

class ResumePDFProcessor:
    """Specialized PDF processor for resume files."""
    
    def __init__(self):
        """Initialize resume PDF processor."""
        self.pdf_parser = PDFParser()
    
    def process_resume_pdf(self, file_path: str) -> dict:
        """
        Process a resume PDF file completely.
        
        Args:
            file_path (str): Path to resume PDF
            
        Returns:
            dict: Processed resume information
        """
        try:
            # Get PDF info
            pdf_info = self.pdf_parser.get_pdf_info(file_path)
            
            # Extract text
            text = self.pdf_parser.extract_text(file_path)
            
            # Basic text analysis
            word_count = len(text.split()) if text else 0
            line_count = len(text.split('\n')) if text else 0
            
            return {
                'file_name': os.path.basename(file_path),
                'file_path': file_path,
                'pdf_info': pdf_info,
                'extracted_text': text,
                'word_count': word_count,
                'line_count': line_count,
                'extraction_success': len(text) > 0,
                'text_quality_score': self._assess_text_quality(text, pdf_info)
            }
        except Exception as e:
            logger.error(f"Error processing resume PDF {file_path}: {e}")
            return {
                'file_name': os.path.basename(file_path),
                'file_path': file_path,
                'extraction_success': False,
                'error': str(e)
            }
    
    def process_multiple_resumes(self, file_paths: List[str]) -> List[dict]:
        """
        Process multiple resume PDFs.
        
        Args:
            file_paths (list): List of PDF file paths
            
        Returns:
            list: List of processed resume dictionaries
        """
        results = []
        for file_path in file_paths:
            result = self.process_resume_pdf(file_path)
            results.append(result)
        return results
    
    def _assess_text_quality(self, text: str, pdf_info: dict) -> float:
        """
        Assess the quality of extracted text.
        
        Args:
            text (str): Extracted text
            pdf_info (dict): PDF information
            
        Returns:
            float: Quality score (0-1)
        """
        if not text:
            return 0.0
        
        score = 0.0
        
        # Check text length (pages * 200 words is reasonable)
        expected_words = pdf_info.get('page_count', 1) * 200
        actual_words = len(text.split())
        
        if actual_words > expected_words * 0.5:
            score += 0.4
        elif actual_words > expected_words * 0.2:
            score += 0.2
        
        # Check for common resume elements
        resume_keywords = ['experience', 'education', 'skills', 'work', 'position', 'company']
        keyword_matches = sum(1 for keyword in resume_keywords if keyword in text.lower())
        score += (keyword_matches / len(resume_keywords)) * 0.4
        
        # Check character diversity (indicates good extraction)
        if len(set(text)) > 50:
            score += 0.2
        
        return min(score, 1.0)

# Convenience functions
def extract_pdf_text(file_path: str, method: str = 'pdfplumber') -> str:
    """
    Convenience function to extract text from a single PDF.
    
    Args:
        file_path (str): Path to PDF file
        method (str): Extraction method
        
    Returns:
        str: Extracted text
    """
    parser = PDFParser()
    return parser.extract_text(file_path, method)

def process_resume_pdfs(file_paths: List[str]) -> List[dict]:
    """
    Convenience function to process multiple resume PDFs.
    
    Args:
        file_paths (list): List of PDF file paths
        
    Returns:
        list: List of processed resume information
    """
    processor = ResumePDFProcessor()
    return processor.process_multiple_resumes(file_paths)

def batch_extract_pdfs(pdf_directory: str) -> List[str]:
    """
    Extract text from all PDFs in a directory.
    
    Args:
        pdf_directory (str): Directory containing PDF files
        
    Returns:
        list: List of extracted texts
    """
    if not os.path.exists(pdf_directory):
        raise FileNotFoundError(f"Directory not found: {pdf_directory}")
    
    pdf_files = [f for f in os.listdir(pdf_directory) 
                 if f.lower().endswith('.pdf')]
    
    if not pdf_files:
        return []
    
    full_paths = [os.path.join(pdf_directory, f) for f in pdf_files]
    parser = PDFParser()
    return parser.extract_text_from_multiple(full_paths)