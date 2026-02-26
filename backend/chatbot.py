"""
chatbot.py — Module RAG (Retrieval-Augmented Generation) Chatbot

Approche : Semantic Extractive RAG
  1. Récupérer les documents pertinents via recherche hybride
  2. Découper chaque document en phrases
  3. Classer les phrases par similarité sémantique avec la question
     (réutilise le SentenceTransformer déjà en mémoire → 0 RAM en plus)
  4. Composer une réponse structurée à partir des meilleurs extraits

Cette méthode est plus fiable qu'un petit LLM génératif (Flan-T5-small)
car elle ne hallucine jamais : chaque phrase vient d'un document réel.
"""

import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from search_engines import HybridSearchEngine


# ── Utilitaires ─────────────────────────────────────────────────────────────

def _split_sentences(text: str) -> list[str]:
    """Découpe un texte en phrases propres."""
    # Split sur . ! ? tout en gardant la ponctuation
    raw = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in raw if len(s.strip()) > 15]
    # Si le texte est court ou sans ponctuation, retourner tel quel
    if not sentences:
        sentences = [text.strip()]
    return sentences


class RetrievalChatbot:
    """
    Chatbot RAG sémantique :
      1. retrieve() → recherche hybride (BM25 + Sémantique)
      2. _rank_sentences() → classement des phrases par pertinence
      3. _compose_answer() → réponse structurée et lisible
      4. answer() → pipeline complet

    Réutilise le modèle SentenceTransformer partagé pour le ranking
    des phrases → aucun modèle supplémentaire à télécharger.
    """

    def __init__(
        self,
        hybrid_engine: HybridSearchEngine,
        model: SentenceTransformer | None = None,
        top_k: int = 3,
        max_sentences: int = 6,
    ):
        self.top_k = top_k
        self.max_sentences = max_sentences
        self.hybrid_engine = hybrid_engine
        # Réutilise le modèle partagé (déjà en mémoire)
        self.model = model if model is not None else hybrid_engine.model
        print("   ✅ Chatbot RAG sémantique initialisé (modèle partagé)")

    def retrieve(self, query: str) -> list[dict]:
        """Récupère les documents les plus pertinents via recherche hybride."""
        return self.hybrid_engine.search(query, top_k=self.top_k)

    def _rank_sentences(
        self, query: str, docs: list[dict]
    ) -> list[dict]:
        """
        Extrait et classe toutes les phrases des documents récupérés
        par similarité cosinus avec la question.

        Retourne une liste de {sentence, title, doc_id, similarity}.
        """
        all_sentences = []
        for doc in docs:
            sentences = _split_sentences(doc["content"])
            for sent in sentences:
                all_sentences.append({
                    "sentence": sent,
                    "title": doc["title"],
                    "doc_id": doc["id"],
                })

        if not all_sentences:
            return []

        # Encoder la question et toutes les phrases en une seule passe
        texts = [s["sentence"] for s in all_sentences]
        embeddings = self.model.encode([query] + texts, show_progress_bar=False)
        query_emb = embeddings[0:1]
        sent_embs = embeddings[1:]

        # Similarité cosinus
        similarities = cosine_similarity(query_emb, sent_embs).flatten()

        # Attacher les scores et trier
        for i, entry in enumerate(all_sentences):
            entry["similarity"] = float(similarities[i])

        all_sentences.sort(key=lambda x: x["similarity"], reverse=True)

        # Dédupliquer (éviter les phrases quasi-identiques)
        seen = set()
        unique = []
        for entry in all_sentences:
            normalized = entry["sentence"].lower().strip()
            if normalized not in seen:
                seen.add(normalized)
                unique.append(entry)

        return unique[: self.max_sentences]

    def _compose_answer(
        self, query: str, ranked_sentences: list[dict], docs: list[dict]
    ) -> str:
        """
        Compose une réponse structurée et lisible à partir des phrases
        les mieux classées. Organise par document source.
        """
        if not ranked_sentences:
            return "I couldn't find specific information to answer your question."

        # ── Phrase d'introduction ───────────────────────────────────────────
        top_title = ranked_sentences[0]["title"]
        answer_parts = [
            f"Based on the documents in our knowledge base, "
            f"here is what I found about **\"{query}\"**:\n"
        ]

        # ── Regrouper les phrases par document source ──────────────────────
        doc_groups: dict[str, list[str]] = {}
        for entry in ranked_sentences:
            title = entry["title"]
            if title not in doc_groups:
                doc_groups[title] = []
            doc_groups[title].append(entry["sentence"])

        # ── Construire la réponse par source ───────────────────────────────
        for title, sentences in doc_groups.items():
            answer_parts.append(f"\n**{title}:**")
            combined = " ".join(sentences)
            # Si c'est un seul fragment court, afficher directement
            if len(combined) < 200:
                answer_parts.append(f"  {combined}")
            else:
                # Afficher chaque phrase comme un point
                for sent in sentences:
                    answer_parts.append(f"  • {sent}")

        # ── Phrase de conclusion si plusieurs sources ──────────────────────
        if len(doc_groups) > 1:
            titles = list(doc_groups.keys())
            answer_parts.append(
                f"\nThis answer was synthesized from {len(doc_groups)} documents: "
                + ", ".join(f"*{t}*" for t in titles)
                + "."
            )

        return "\n".join(answer_parts)

    def answer(self, query: str) -> dict:
        """
        Pipeline RAG complet :
          1. Récupérer les documents pertinents
          2. Classer les phrases par similarité sémantique
          3. Composer une réponse structurée
          4. Retourner la réponse + les sources
        """
        # ── Étape 1 : Retrieval ─────────────────────────────────────────────
        retrieved_docs = self.retrieve(query)

        if not retrieved_docs:
            return {
                "answer": (
                    "I couldn't find any relevant information for your query. "
                    "Please try rephrasing your question or using different keywords."
                ),
                "sources": [],
                "query": query,
            }

        # ── Étape 2 : Sentence Ranking ──────────────────────────────────────
        ranked = self._rank_sentences(query, retrieved_docs)

        # ── Étape 3 : Composition ───────────────────────────────────────────
        answer_text = self._compose_answer(query, ranked, retrieved_docs)

        # ── Sources ─────────────────────────────────────────────────────────
        sources = [
            {"id": doc["id"], "title": doc["title"], "score": doc["score"]}
            for doc in retrieved_docs
        ]

        return {
            "answer": answer_text,
            "sources": sources,
            "query": query,
        }
