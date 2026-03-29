"""
Custom TF-IDF Vectorizer — implemented from scratch.
No sklearn, gensim, or any external NLP library is used.
Only Python standard library + math.
"""

import re
import math
from collections import defaultdict
from typing import Dict, List, Tuple



# Stop-words (hand-crafted minimal set — no NLTK / spaCy)

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "not", "no", "nor",
    "so", "yet", "both", "either", "neither", "as", "than", "then", "that",
    "this", "these", "those", "it", "its", "they", "their", "them", "we",
    "our", "us", "you", "your", "i", "my", "me", "he", "she", "his", "her",
    "him", "who", "which", "what", "how", "when", "where", "why", "all",
    "each", "every", "more", "most", "also", "about", "into", "such", "up",
    "out", "if", "there", "than", "only", "just", "other", "some", "any",
    "over", "after", "before", "through", "during", "between", "among",
    "while", "although", "because", "since", "unless", "until", "whether",
}


def tokenize(text: str) -> List[str]:
    """
    Lowercase → remove non-alpha characters → split on whitespace →
    filter stop-words and short tokens → basic suffix stripping.
    """
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [
        _stem(t) for t in tokens
        if t not in STOP_WORDS and len(t) > 2
    ]
    return tokens


def _stem(word: str) -> str:
    """
    Lightweight rule-based suffix stripping (no NLTK Porter stemmer).
    Handles the most common English suffixes well enough for TF-IDF.
    """
    if len(word) <= 4:
        return word
    for suffix, replacement in [
        ("ational", "ate"), ("tional", "tion"), ("enci", "ence"),
        ("anci", "ance"), ("izer", "ize"), ("ising", "ise"),
        ("izing", "ize"), ("isation", "ise"), ("ization", "ize"),
        ("nesses", ""), ("ments", "ment"), ("ment", ""),
        ("ings", ""), ("ing", ""), ("edly", "ed"), ("edly", ""),
        ("ness", ""), ("tion", ""), ("sion", ""), ("ations", ""),
        ("ities", "ity"), ("ity", ""), ("ives", "ive"), ("ive", ""),
        ("ical", "ic"), ("ics", ""), ("ful", ""), ("less", ""),
        ("ally", "al"), ("ly", ""), ("ers", "er"), ("er", ""),
        ("ies", "y"), ("es", ""), ("s", ""),
    ]:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: len(word) - len(suffix)] + replacement
    return word



# TF-IDF implementation


class TFIDFVectorizer:
    """
    Manual TF-IDF vectorizer.

    After calling fit(corpus), each document is represented as a sparse
    dict {term: tfidf_weight}.  cosine_similarity() compares two such dicts.
    """

    def __init__(self):
        self.vocab: Dict[str, int] = {}       # term → index
        self.idf: Dict[str, float] = {}       # term → IDF value
        self.doc_vectors: Dict[str, Dict[str, float]] = {}  # filename → vector


    # Fit

    def fit(self, documents: Dict[str, str]) -> None:
        """
        Build vocabulary + IDF table from a corpus.

        documents: {filename: raw_text}
        """
        N = len(documents)
        if N == 0:
            return

        # Document frequency: how many docs contain each term
        df: Dict[str, int] = defaultdict(int)
        tokenized_docs: Dict[str, List[str]] = {}

        for fname, text in documents.items():
            tokens = tokenize(text)
            tokenized_docs[fname] = tokens
            for term in set(tokens):          # unique terms per doc
                df[term] += 1

        # Build vocabulary from all terms that appear in ≥1 doc
        self.vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}

        # IDF  =  log( (N + 1) / (df + 1) ) + 1   (smoothed)
        self.idf = {
            term: math.log((N + 1) / (count + 1)) + 1
            for term, count in df.items()
        }

        # Build TF-IDF vectors for every document
        self.doc_vectors = {}
        for fname, tokens in tokenized_docs.items():
            self.doc_vectors[fname] = self._tfidf_vector(tokens)


    # Transform a single piece of text (e.g. a query)

    def transform(self, text: str) -> Dict[str, float]:
        """Return a TF-IDF vector (sparse dict) for arbitrary text."""
        tokens = tokenize(text)
        return self._tfidf_vector(tokens)


    # Internal helpers

    def _tfidf_vector(self, tokens: List[str]) -> Dict[str, float]:
        """
        Compute TF-IDF for a list of tokens.

        TF  = count(term, doc) / len(doc)    (raw relative frequency)
        IDF = from the fitted corpus  (0 for unseen terms)
        """
        if not tokens:
            return {}

        tf: Dict[str, float] = defaultdict(float)
        for t in tokens:
            tf[t] += 1
        total = len(tokens)

        vector: Dict[str, float] = {}
        for term, count in tf.items():
            raw_tf = count / total
            idf_val = self.idf.get(term, 0.0)   # unseen query terms get 0
            if idf_val > 0:
                vector[term] = raw_tf * idf_val
        return vector


    # Cosine similarity (manual — no numpy)

    @staticmethod
    def cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
        """
        cosine(A, B) = (A · B) / (|A| * |B|)

        Both vectors are sparse dicts.  Only shared keys contribute to the
        dot-product, which is efficient for high-dimensional sparse vectors.
        """
        if not vec_a or not vec_b:
            return 0.0

        # Dot product — iterate over the smaller vector
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a

        dot = sum(vec_a[t] * vec_b[t] for t in vec_a if t in vec_b)

        # Magnitudes
        mag_a = math.sqrt(sum(v * v for v in vec_a.values()))
        mag_b = math.sqrt(sum(v * v for v in vec_b.values()))

        if mag_a == 0 or mag_b == 0:
            return 0.0

        return dot / (mag_a * mag_b)
