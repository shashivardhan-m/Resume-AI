import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class TextPreprocessor:
    """Text preprocessing class for cleaning and normalizing text data."""
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        # Add custom stopwords relevant to resumes
        self.custom_stopwords = {
            'resume', 'cv', 'curriculum', 'vitae', 'job', 'position', 
            'application', 'candidate', 'applicant', 'work', 'experience'
        }
        self.stop_words.update(self.custom_stopwords)
    
    def clean_text(self, text):
        """
        Clean text by removing special characters, extra whitespace, and normalizing case.
        
        Args:
            text (str): Input text to clean
            
        Returns:
            str: Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove phone numbers
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text):
        """
        Tokenize text into words.
        
        Args:
            text (str): Input text
            
        Returns:
            list: List of tokens
        """
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens):
        """
        Remove stopwords from tokenized text.
        
        Args:
            tokens (list): List of tokens
            
        Returns:
            list: Tokens without stopwords
        """
        return [token for token in tokens if token not in self.stop_words and len(token) > 2]
    
    def lemmatize(self, tokens):
        """
        Lemmatize tokens to their base form.
        
        Args:
            tokens (list): List of tokens
            
        Returns:
            list: Lemmatized tokens
        """
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess(self, text):
        """
        Complete preprocessing pipeline.
        
        Args:
            text (str): Raw input text
            
        Returns:
            str: Preprocessed text ready for vectorization
        """
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(cleaned_text)
        
        # Remove stopwords
        filtered_tokens = self.remove_stopwords(tokens)
        
        # Lemmatize
        lemmatized_tokens = self.lemmatize(filtered_tokens)
        
        # Join back to string
        return ' '.join(lemmatized_tokens)
    
    def preprocess_batch(self, texts):
        """
        Preprocess multiple texts efficiently.
        
        Args:
            texts (list): List of text strings
            
        Returns:
            list: List of preprocessed texts
        """
        return [self.preprocess(text) for text in texts]

# Utility functions
def get_preprocessor():
    """Factory function to get a preprocessor instance."""
    return TextPreprocessor()

def preprocess_text(text):
    """
    Convenience function for quick preprocessing.
    
    Args:
        text (str): Input text
        
    Returns:
        str: Preprocessed text
    """
    preprocessor = get_preprocessor()
    return preprocessor.preprocess(text)