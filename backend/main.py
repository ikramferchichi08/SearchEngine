"""
main.py — FastAPI Backend
Points de terminaison :
  GET    /search?q=...&method=...&page=...&page_size=...  → Recherche paginée
  POST   /chat                                             → Chatbot RAG
  POST   /documents                                        → Ajouter un document
  DELETE /documents/{doc_id}                                → Supprimer un document

Améliorations :
  - Modèle SentenceTransformer chargé UNE SEULE fois et partagé
  - CORS restreint aux origines autorisées
  - Pagination des résultats
  - Gestion dynamique des documents (ajout/suppression)
"""

from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import os

from sentence_transformers import SentenceTransformer
from search_engines import TFIDFSearchEngine, SemanticSearchEngine, HybridSearchEngine
from chatbot import RetrievalChatbot

# ═══════════════════════════════════════════════════════════════════════════════
# Initialisation de l'application
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="Search Engine API",
    description="Moteur de recherche intelligent avec recherche hybride et chatbot RAG",
    version="2.0.0",
)

# ── CORS Middleware (origines restreintes) ──────────────────────────────────
ALLOWED_ORIGINS = [
    "http://localhost:5173",   # Vite dev server
    "http://localhost:5174",   # Vite fallback port
    "http://localhost:3000",   # CRA dev server
    "http://127.0.0.1:5173",
    "http://127.0.0.1:5174",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

# ── Chargement des données ─────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "documents.csv")
documents = pd.read_csv(DATA_PATH)

print("📄 Chargement des données... ({} documents)".format(len(documents)))

# ── Modèle SentenceTransformer partagé (chargé UNE SEULE fois) ────────────
print("🔧 Chargement du modèle SentenceTransformer (instance unique)...")
shared_model = SentenceTransformer("all-MiniLM-L6-v2")

# ── Initialisation des moteurs (partagent le même modèle) ─────────────────
print("🔧 Initialisation du moteur TF-IDF...")
tfidf_engine = TFIDFSearchEngine(documents)

print("🔧 Initialisation du moteur sémantique (modèle partagé)...")
semantic_engine = SemanticSearchEngine(documents, model=shared_model)

print("🔧 Initialisation du moteur hybride (modèle partagé)...")
hybrid_engine = HybridSearchEngine(documents, model=shared_model)

print("🤖 Initialisation du chatbot RAG sémantique...")
chatbot = RetrievalChatbot(hybrid_engine=hybrid_engine, model=shared_model)

print("✅ Tous les moteurs sont prêts !")

# ═══════════════════════════════════════════════════════════════════════════════
# Modèles Pydantic
# ═══════════════════════════════════════════════════════════════════════════════

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    query: str

class DocumentCreate(BaseModel):
    title: str
    content: str
    category: str

class SearchResult(BaseModel):
    id: int
    title: str
    content: str
    category: str
    score: float
    method: str

# ═══════════════════════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/")
def root():
    return {
        "message": "Search Engine API v2.0 is running",
        "document_count": len(documents),
        "endpoints": {
            "search": "GET /search?q=...&method=hybrid&page=1&page_size=5",
            "chat": "POST /chat {message: '...'}",
            "add_document": "POST /documents {title, content, category}",
            "delete_document": "DELETE /documents/{id}",
        },
    }


@app.get("/search")
def search(
    q: str = Query(..., description="La requête de recherche"),
    method: str = Query("hybrid", description="Méthode: tfidf, semantic, hybrid"),
    page: int = Query(1, description="Numéro de page", ge=1),
    page_size: int = Query(5, description="Résultats par page", ge=1, le=50),
):
    """
    Endpoint de recherche avec pagination.
    Supporte 3 méthodes : tfidf, semantic, hybrid
    """
    method = method.lower()
    total_needed = page * page_size

    if method == "tfidf":
        all_results = tfidf_engine.search(q, top_k=total_needed)
    elif method == "semantic":
        all_results = semantic_engine.search(q, top_k=total_needed)
    elif method == "hybrid":
        all_results = hybrid_engine.search(q, top_k=total_needed)
    else:
        raise HTTPException(status_code=400, detail=f"Méthode inconnue: {method}")

    # Pagination
    start = (page - 1) * page_size
    paginated = all_results[start:start + page_size]

    return {
        "query": q,
        "method": method,
        "page": page,
        "page_size": page_size,
        "count": len(paginated),
        "total_results": len(all_results),
        "has_more": len(all_results) > page * page_size,
        "results": paginated,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Endpoint chatbot RAG.
    Envoie une question, reçoit une réponse générée par LLM + sources.
    """
    response = chatbot.answer(request.message)
    return response


@app.post("/documents")
def add_document(doc: DocumentCreate):
    """Ajouter un nouveau document à la base et reconstruire les index."""
    global documents

    new_id = int(documents["id"].max()) + 1 if len(documents) > 0 else 1
    new_row = pd.DataFrame([{
        "id": new_id,
        "title": doc.title,
        "content": doc.content,
        "category": doc.category,
    }])
    documents = pd.concat([documents, new_row], ignore_index=True)

    # Sauvegarder et reconstruire les index
    documents.to_csv(DATA_PATH, index=False)
    _rebuild_all_engines()

    return {"message": f"Document ajouté avec id={new_id}", "id": new_id}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: int):
    """Supprimer un document par son ID et reconstruire les index."""
    global documents

    if doc_id not in documents["id"].values:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} non trouvé")

    documents = documents[documents["id"] != doc_id].reset_index(drop=True)

    # Sauvegarder et reconstruire les index
    documents.to_csv(DATA_PATH, index=False)
    _rebuild_all_engines()

    return {"message": f"Document {doc_id} supprimé"}


def _rebuild_all_engines():
    """Reconstruit tous les moteurs de recherche après modification des documents."""
    tfidf_engine.rebuild(documents)
    semantic_engine.rebuild(documents)
    hybrid_engine.rebuild(documents)
