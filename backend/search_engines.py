"""
search_engines.py — Trois moteurs de recherche
  1. TFIDFSearchEngine       → Recherche par TF-IDF (scikit-learn)
  2. SemanticSearchEngine    → Recherche sémantique (sentence-transformers)
  3. HybridSearchEngine      → BM25 + Sémantique avec fusion des scores

Améliorations :
  - Modèle SentenceTransformer partagé (passé en paramètre)
  - BM25 utilise un index inversé pour une recherche O(q) au lieu de O(n*q)
  - Stemming Porter intégré au preprocessing
"""

import math
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

from preprocessing import simple_tokenize, preprocess_text


# ═══════════════════════════════════════════════════════════════════════════════
# 1. TF-IDF Search Engine
# ═══════════════════════════════════════════════════════════════════════════════

class TFIDFSearchEngine:
    """Moteur de recherche basé sur TF-IDF + cosine similarity."""

    def __init__(self, documents: pd.DataFrame):
        self.documents = documents.copy()
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.documents["content"].tolist()
        )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                row = self.documents.iloc[idx]
                results.append({
                    "id": int(row["id"]),
                    "title": row["title"],
                    "content": row["content"],
                    "category": row["category"],
                    "score": round(float(scores[idx]), 4),
                    "method": "TF-IDF",
                })
        return results

    def rebuild(self, documents: pd.DataFrame):
        """Reconstruit l'index après modification des documents."""
        self.documents = documents.copy()
        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.documents["content"].tolist()
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Semantic Search Engine  (sentence-transformers, modèle partagé)
# ═══════════════════════════════════════════════════════════════════════════════

class SemanticSearchEngine:
    """Moteur de recherche sémantique à base d'embeddings."""

    def __init__(
        self,
        documents: pd.DataFrame,
        model: SentenceTransformer | None = None,
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.documents = documents.copy()
        # Réutilise un modèle partagé ou en crée un nouveau
        self.model = model if model is not None else SentenceTransformer(model_name)
        self._compute_embeddings()

    def _compute_embeddings(self):
        corpus = [
            preprocess_text(row["title"] + " " + row["content"])
            for _, row in self.documents.iterrows()
        ]
        self.embeddings = self.model.encode(corpus, show_progress_bar=False)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_emb = self.model.encode([preprocess_text(query)])
        scores = cosine_similarity(query_emb, self.embeddings).flatten()
        top_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0.1:
                row = self.documents.iloc[idx]
                results.append({
                    "id": int(row["id"]),
                    "title": row["title"],
                    "content": row["content"],
                    "category": row["category"],
                    "score": round(float(scores[idx]), 4),
                    "method": "Semantic",
                })
        return results

    def rebuild(self, documents: pd.DataFrame):
        """Reconstruit les embeddings après modification des documents."""
        self.documents = documents.copy()
        self._compute_embeddings()


# ═══════════════════════════════════════════════════════════════════════════════
# 3. BM25 avec Index Inversé (scalable)
# ═══════════════════════════════════════════════════════════════════════════════

class BM25:
    """
    Implémentation de BM25 avec index inversé.
    Complexité de recherche : O(somme des posting lists des termes de la requête)
    au lieu de O(N * |query|) dans la version naïve.
    """

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.N = len(corpus_tokens)
        self.doc_lengths = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_lengths) / self.N if self.N > 0 else 1

        # ── Construire l'index inversé ──────────────────────────────────
        # Format : {terme -> [(doc_idx, term_frequency), ...]}
        self.inverted_index: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.idf: dict[str, float] = {}

        df: dict[str, int] = defaultdict(int)
        for doc_idx, doc_tokens in enumerate(corpus_tokens):
            tf_counter: dict[str, int] = defaultdict(int)
            for token in doc_tokens:
                tf_counter[token] += 1
            for term, tf in tf_counter.items():
                self.inverted_index[term].append((doc_idx, tf))
                df[term] += 1

        # Pré-calcul de l'IDF
        for term, freq in df.items():
            self.idf[term] = math.log((self.N - freq + 0.5) / (freq + 0.5) + 1)

    def score(self, query_tokens: list[str]) -> np.ndarray:
        """Calcule les scores BM25 en utilisant l'index inversé."""
        scores = np.zeros(self.N)
        for qi in query_tokens:
            if qi not in self.idf:
                continue
            idf_val = self.idf[qi]
            # Parcourir uniquement les documents contenant le terme (posting list)
            for doc_idx, tf in self.inverted_index[qi]:
                dl = self.doc_lengths[doc_idx]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[doc_idx] += idf_val * (numerator / denominator)
        return scores


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Hybrid Search Engine  (BM25 + Semantic, modèle partagé)
# ═══════════════════════════════════════════════════════════════════════════════

class HybridSearchEngine:
    """
    Recherche hybride : fusionne les scores BM25 et sémantiques.
    Utilise une combinaison pondérée (alpha) des deux approches.
    Le modèle SentenceTransformer est partagé pour économiser la mémoire.
    """

    def __init__(
        self,
        documents: pd.DataFrame,
        model: SentenceTransformer | None = None,
        model_name: str = "all-MiniLM-L6-v2",
        alpha: float = 0.5,
    ):
        self.documents = documents.copy()
        self.alpha = alpha  # poids du score sémantique (1-alpha = BM25)
        self.model = model if model is not None else SentenceTransformer(model_name)

        self._build_indexes()

    def _build_indexes(self):
        """Construit les index BM25 et les embeddings sémantiques."""
        # Index BM25 avec index inversé
        corpus_tokens = [
            simple_tokenize(row["title"] + " " + row["content"])
            for _, row in self.documents.iterrows()
        ]
        self.bm25 = BM25(corpus_tokens)

        # Embeddings sémantiques
        corpus_text = [
            preprocess_text(row["title"] + " " + row["content"])
            for _, row in self.documents.iterrows()
        ]
        self.embeddings = self.model.encode(corpus_text, show_progress_bar=False)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        # Scores BM25
        query_tokens = simple_tokenize(query)
        bm25_scores = self.bm25.score(query_tokens)

        # Scores sémantiques
        query_emb = self.model.encode([preprocess_text(query)])
        sem_scores = cosine_similarity(query_emb, self.embeddings).flatten()

        # Normalisation min-max
        def normalize(arr):
            min_v, max_v = arr.min(), arr.max()
            if max_v - min_v == 0:
                return np.zeros_like(arr)
            return (arr - min_v) / (max_v - min_v)

        bm25_norm = normalize(bm25_scores)
        sem_norm = normalize(sem_scores)

        # Fusion pondérée
        combined = (1 - self.alpha) * bm25_norm + self.alpha * sem_norm

        top_indices = combined.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            if combined[idx] > 0.01:
                row = self.documents.iloc[idx]
                results.append({
                    "id": int(row["id"]),
                    "title": row["title"],
                    "content": row["content"],
                    "category": row["category"],
                    "score": round(float(combined[idx]), 4),
                    "bm25_score": round(float(bm25_norm[idx]), 4),
                    "semantic_score": round(float(sem_norm[idx]), 4),
                    "method": "Hybrid",
                })
        return results

    def rebuild(self, documents: pd.DataFrame):
        """Reconstruit tous les index après modification des documents."""
        self.documents = documents.copy()
        self._build_indexes()
