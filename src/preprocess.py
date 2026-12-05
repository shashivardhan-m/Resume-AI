"""Lightweight, offline-safe resume text preprocessing.

The tokenizer is intentionally conservative about technical tokens so that
skills such as ``C++``, ``C#``, ``.NET``, ``Node.js`` and ``CI/CD`` survive
preprocessing and can be matched by the TF-IDF engine.
"""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Characters that are meaningful inside technical terms. We keep letters,
# digits and the punctuation that appears in real skill names:
#   c++  c#  .net  node.js  ci/cd  full-stack  tcp/ip
_ALLOWED_CHARS_RE = re.compile(r"[^a-z0-9+#./\-@\s]")
# A token may start with a dot (".net") and otherwise must start with a
# letter/digit, followed by any allowed technical characters.
_TOKEN_RE = re.compile(r"\.?[a-z0-9][a-z0-9+#./\-@]*")


def technical_tokenizer(text: str):
    """Tokenize already-cleaned text while preserving technical terms.

    This is used both by :class:`TextPreprocessor` and by the TF-IDF
    vectorizer so that both sides of the ATS comparison use identical rules.
    """
    if not isinstance(text, str):
        return []
    return _TOKEN_RE.findall(text.lower())


class TextPreprocessor:
    """Normalize resume and job-description text without downloading corpora."""

    def __init__(self):
        self.stop_words = set(ENGLISH_STOP_WORDS)
        self.custom_stopwords = {
            "resume", "cv", "curriculum", "vitae", "job", "position",
            "application", "candidate", "applicant",
        }
        self.stop_words.update(self.custom_stopwords)

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r"\S+@\S+", " ", text)
        text = re.sub(r"\b(?:\+?\d[\d .()/-]{7,}\d)\b", " ", text)
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        # Preserve technology tokens such as c++, c#, .net, node.js and ci/cd.
        text = _ALLOWED_CHARS_RE.sub(" ", text)
        return re.sub(r"\s+", " ", text).strip()

    def tokenize(self, text):
        return technical_tokenizer(self.clean_text(text))

    def remove_stopwords(self, tokens):
        return [t for t in tokens if t not in self.stop_words and len(t) > 1]

    def lemmatize(self, tokens):
        # Keep original terms: crude suffix stripping can corrupt technical skills.
        return list(tokens)

    def preprocess(self, text):
        tokens = self.remove_stopwords(self.tokenize(text))
        return " ".join(self.lemmatize(tokens))

    def preprocess_batch(self, texts):
        return [self.preprocess(text) for text in texts]


def get_preprocessor():
    return TextPreprocessor()


def preprocess_text(text):
    return get_preprocessor().preprocess(text)