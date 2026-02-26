"""
test_search.py — Tests unitaires pour le moteur de recherche

Exécuter : python -m pytest tests/ -v
"""

import sys
import os
import pytest
import pandas as pd

# Ajouter le dossier parent au path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from preprocessing import simple_tokenize, preprocess_text, stem_word
from search_engines import TFIDFSearchEngine, SemanticSearchEngine, HybridSearchEngine, BM25


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def sample_documents():
    """Petit jeu de données pour les tests."""
    return pd.DataFrame([
        {"id": 1, "title": "Machine Learning Basics", "content": "Machine learning uses algorithms to learn from data and make predictions.", "category": "AI"},
        {"id": 2, "title": "Deep Learning", "content": "Deep learning is a subset of machine learning using neural networks with multiple layers.", "category": "AI"},
        {"id": 3, "title": "Web Development", "content": "Web development involves building websites using HTML, CSS, and JavaScript.", "category": "Web"},
        {"id": 4, "title": "Natural Language Processing", "content": "NLP enables computers to understand and generate human language using various techniques.", "category": "NLP"},
        {"id": 5, "title": "Search Engines", "content": "Search engines retrieve relevant documents from large collections based on user queries.", "category": "Search"},
    ])


@pytest.fixture
def tfidf_engine(sample_documents):
    return TFIDFSearchEngine(sample_documents)


@pytest.fixture
def bm25_tokens(sample_documents):
    corpus = [
        simple_tokenize(row["title"] + " " + row["content"])
        for _, row in sample_documents.iterrows()
    ]
    return BM25(corpus)


# ═══════════════════════════════════════════════════════════════════════════════
# Tests: Preprocessing
# ═══════════════════════════════════════════════════════════════════════════════

class TestPreprocessing:
    def test_simple_tokenize_lowercases(self):
        tokens = simple_tokenize("Hello World")
        assert all(t == t.lower() for t in tokens)

    def test_simple_tokenize_removes_stopwords(self):
        tokens = simple_tokenize("the quick brown fox is jumping")
        assert "the" not in tokens
        assert "is" not in tokens

    def test_simple_tokenize_removes_punctuation(self):
        tokens = simple_tokenize("hello, world! how are you?")
        assert all("," not in t and "!" not in t and "?" not in t for t in tokens)

    def test_simple_tokenize_applies_stemming(self):
        tokens = simple_tokenize("searching running learning")
        # Stemmed versions should be shorter than originals
        assert "search" in tokens or "search" in [t[:6] for t in tokens]

    def test_stem_word_basic(self):
        assert stem_word("running") == "run"
        assert stem_word("searches") == "search"
        assert stem_word("learning") == "learn"

    def test_preprocess_text_lowercases(self):
        result = preprocess_text("Hello WORLD")
        assert result == "hello world"

    def test_preprocess_text_removes_special_chars(self):
        result = preprocess_text("hello! @world #test")
        assert result == "hello world test"

    def test_preprocess_text_normalizes_spaces(self):
        result = preprocess_text("hello    world")
        assert result == "hello world"


# ═══════════════════════════════════════════════════════════════════════════════
# Tests: TF-IDF Search Engine
# ═══════════════════════════════════════════════════════════════════════════════

class TestTFIDFEngine:
    def test_returns_results(self, tfidf_engine):
        results = tfidf_engine.search("machine learning", top_k=3)
        assert len(results) > 0

    def test_top_result_is_relevant(self, tfidf_engine):
        results = tfidf_engine.search("machine learning", top_k=1)
        assert "machine" in results[0]["title"].lower() or "machine" in results[0]["content"].lower()

    def test_results_have_required_fields(self, tfidf_engine):
        results = tfidf_engine.search("web development", top_k=1)
        required_fields = {"id", "title", "content", "category", "score", "method"}
        assert required_fields.issubset(set(results[0].keys()))

    def test_results_sorted_by_score(self, tfidf_engine):
        results = tfidf_engine.search("learning", top_k=5)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_method_is_tfidf(self, tfidf_engine):
        results = tfidf_engine.search("machine learning", top_k=1)
        assert results[0]["method"] == "TF-IDF"

    def test_empty_query_returns_no_results(self, tfidf_engine):
        results = tfidf_engine.search("xyznonexistent", top_k=5)
        assert len(results) == 0

    def test_top_k_limits_results(self, tfidf_engine):
        results = tfidf_engine.search("learning", top_k=2)
        assert len(results) <= 2


# ═══════════════════════════════════════════════════════════════════════════════
# Tests: BM25 Inverted Index
# ═══════════════════════════════════════════════════════════════════════════════

class TestBM25:
    def test_inverted_index_built(self, bm25_tokens):
        assert len(bm25_tokens.inverted_index) > 0

    def test_idf_computed(self, bm25_tokens):
        assert len(bm25_tokens.idf) > 0

    def test_score_returns_array(self, bm25_tokens):
        scores = bm25_tokens.score(simple_tokenize("machine learning"))
        assert len(scores) == 5  # 5 documents

    def test_relevant_doc_scores_higher(self, bm25_tokens):
        scores = bm25_tokens.score(simple_tokenize("machine learning"))
        # Document 0 (Machine Learning Basics) should score high
        assert scores[0] > 0

    def test_unknown_terms_score_zero(self, bm25_tokens):
        scores = bm25_tokens.score(["xyznonexistent"])
        assert all(s == 0 for s in scores)


# ═══════════════════════════════════════════════════════════════════════════════
# Tests: Hybrid Search Engine
# ═══════════════════════════════════════════════════════════════════════════════

class TestHybridEngine:
    def test_returns_results(self, sample_documents):
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        engine = HybridSearchEngine(sample_documents, model=model, alpha=0.5)
        results = engine.search("machine learning", top_k=3)
        assert len(results) > 0

    def test_results_have_hybrid_fields(self, sample_documents):
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        engine = HybridSearchEngine(sample_documents, model=model)
        results = engine.search("machine learning", top_k=1)
        assert "bm25_score" in results[0]
        assert "semantic_score" in results[0]
        assert results[0]["method"] == "Hybrid"


# ═══════════════════════════════════════════════════════════════════════════════
# Tests: Rebuild (gestion dynamique des documents)
# ═══════════════════════════════════════════════════════════════════════════════

class TestRebuild:
    def test_tfidf_rebuild(self, tfidf_engine, sample_documents):
        new_doc = pd.DataFrame([{
            "id": 6, "title": "Quantum Computing",
            "content": "Quantum computing uses qubits for computation.",
            "category": "Quantum"
        }])
        updated = pd.concat([sample_documents, new_doc], ignore_index=True)
        tfidf_engine.rebuild(updated)
        results = tfidf_engine.search("quantum computing", top_k=1)
        assert len(results) > 0
        assert "quantum" in results[0]["title"].lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
