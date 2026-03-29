"""
Document indexer.
Loads all .txt files from the documents/ folder and builds a TF-IDF index.
"""

import os
from typing import Dict, List, Tuple

from app.vectorizer import TFIDFVectorizer


class DocumentIndex:
    """
    Manages the corpus and exposes a search() method.

    Usage:
        index = DocumentIndex("documents/")
        index.build()
        results = index.search("artificial intelligence in finance", top_k=3)
    """

    def __init__(self, documents_dir: str):
        self.documents_dir = documents_dir
        self.vectorizer = TFIDFVectorizer()
        self.raw_texts: Dict[str, str] = {}   # filename → raw text
        self._built = False


    # Build / rebuild index

    def build(self) -> int:
        """
        Read all .txt files and (re)build the TF-IDF index.
        Returns the number of documents indexed.
        """
        self.raw_texts = {}

        if not os.path.isdir(self.documents_dir):
            raise FileNotFoundError(
                f"Documents directory not found: {self.documents_dir}"
            )

        for fname in sorted(os.listdir(self.documents_dir)):
            if not fname.lower().endswith(".txt"):
                continue
            fpath = os.path.join(self.documents_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                    self.raw_texts[fname] = f.read()
            except OSError as exc:
                print(f"[WARN] Could not read {fpath}: {exc}")

        self.vectorizer = TFIDFVectorizer()
        self.vectorizer.fit(self.raw_texts)
        self._built = True
        return len(self.raw_texts)


    # Search

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Rank all documents against the query using cosine similarity.

        Returns a list of dicts:
            {
                "document": str,
                "score":    float,
                "snippet":  str,
            }
        sorted by score descending, limited to top_k results.
        """
        if not self._built:
            raise RuntimeError("Index has not been built. Call build() first.")

        if not query.strip():
            return []

        query_vec = self.vectorizer.transform(query)

        scores: List[Tuple[str, float]] = []
        for fname, doc_vec in self.vectorizer.doc_vectors.items():
            sim = self.vectorizer.cosine_similarity(query_vec, doc_vec)
            scores.append((fname, sim))

        # Sort by similarity descending
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for fname, score in scores[:top_k]:
            results.append(
                {
                    "document": fname,
                    "score": round(score, 4),
                    "snippet": self._snippet(fname),
                }
            )
        return results


    # Helpers

    def _snippet(self, fname: str) -> str:
        """Return first 2 lines or 200 characters, whichever is shorter."""
        text = self.raw_texts.get(fname, "")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        two_lines = " ".join(lines[:2])
        return two_lines[:200].rstrip() + ("..." if len(two_lines) > 200 else "")

    @property
    def doc_count(self) -> int:
        return len(self.raw_texts)

    @property
    def is_built(self) -> bool:
        return self._built
