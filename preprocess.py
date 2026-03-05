"""
preprocess.py
-------------
Text preprocessing utilities for Fake News Detection.
Handles cleaning, tokenization, stopword removal, and lemmatization.
"""

import re
import string
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag

# Pre-compile regex patterns for performance
URL_PATTERN = re.compile(r"http\S+|www\S+|https\S+", flags=re.MULTILINE)
HTML_PATTERN = re.compile(r"<.*?>")
BRACKET_PATTERN = re.compile(r"\[.*?\]|\(.*?\)")
PUNCT_DIGIT_MAP = str.maketrans("", "", string.punctuation + string.digits)

# Lazy-load NLTK resources to save memory and avoid contention in multiprocessing
_RESOURCES_DOWNLOADED = False

def download_nltk_resources():
    global _RESOURCES_DOWNLOADED
    if _RESOURCES_DOWNLOADED:
        return
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except (LookupError, OSError):
            nltk.download(name, quiet=True)
    _RESOURCES_DOWNLOADED = True

# Global variables initialized on first use
_lemmatizer = None
_STOP_WORDS = None

def _get_resources():
    global _lemmatizer, _STOP_WORDS
    if _lemmatizer is None:
        download_nltk_resources()
        _lemmatizer = WordNetLemmatizer()
        _STOP_WORDS = set(stopwords.words("english"))
    return _lemmatizer, _STOP_WORDS

def get_wordnet_pos(treebank_tag):
    """Map POS tag to first character lemmatize() accepts."""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def clean_text(text: str) -> str:
    """
    Optimized preprocessing pipeline:
    - Pre-compiled regex for speed
    - Efficient translation for punct/digits
    - POS-aware lemmatization
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    lemmatizer, stop_words = _get_resources()

    # Lowercase & Regex cleaning
    text = URL_PATTERN.sub("", text.lower())
    text = HTML_PATTERN.sub("", text)
    text = BRACKET_PATTERN.sub("", text)
    
    # Remove punctuation and digits efficiently
    text = text.translate(PUNCT_DIGIT_MAP)

    # Tokenize
    tokens = word_tokenize(text)
    
    # Filter stopwords and short tokens
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    
    if not tokens:
        return ""

    # POS Tagging and Lemmatization
    tagged_tokens = pos_tag(tokens)
    clean_tokens = [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in tagged_tokens
    ]

    return " ".join(clean_tokens)


if __name__ == "__main__":
    sample = "The government announced a new policy today! Visit https://example.com for more info."
    print("Original :", sample)
    print("Processed:", clean_text(sample))
