"""
preprocessing.py — Module de prétraitement NLP
Contient trois fonctions :
  1. simple_tokenize  → prétraitement lexical pour BM25 (avec stemming)
  2. preprocess_text  → prétraitement sémantique pour les embeddings
  3. stem_word        → stemming Porter via NLTK
"""

import re
import string
from nltk.stem import PorterStemmer

_stemmer = PorterStemmer()

# ── Stopwords anglais (liste compacte) ──────────────────────────────────────
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "each",
    "every", "both", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "just", "because", "but", "and", "or", "if", "while", "about", "up",
    "that", "this", "these", "those", "am", "it", "its", "i", "me", "my",
    "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
    "hers", "herself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "don", "t", "s", "d", "ll", "ve", "re",
}


def stem_word(word: str) -> str:
    """Applique le stemming Porter à un mot."""
    return _stemmer.stem(word)


def simple_tokenize(text: str) -> list[str]:
    """
    Prétraitement lexical pour BM25 :
      - Mise en minuscule
      - Suppression de la ponctuation
      - Tokenization par espaces
      - Suppression des stopwords
      - Stemming Porter (searching → search, etc.)
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [stem_word(t) for t in tokens if t not in STOP_WORDS]
    return tokens


def preprocess_text(text: str) -> str:
    """
    Prétraitement sémantique pour les embeddings :
      - Mise en minuscule
      - Suppression des caractères spéciaux (garde lettres, chiffres, espaces)
      - Normalisation des espaces multiples
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
