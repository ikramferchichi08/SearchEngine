import { useState } from "react";
import SearchPage from "./pages/SearchPage";
import ChatPage from "./pages/ChatPage";
import "./App.css";

function App() {
  const [activeTab, setActiveTab] = useState("search");

  return (
    <div className="app">
      {/* ── Header ──────────────────────────────────── */}
      <header className="app-header">
        <h1 className="app-title">🔍 Search Engine</h1>
        <p className="app-subtitle">
          Moteur de recherche intelligent avec IA
        </p>
        <nav className="tab-nav">
          <button
            className={`tab-btn ${activeTab === "search" ? "active" : ""}`}
            onClick={() => setActiveTab("search")}
          >
            🔎 Recherche
          </button>
          <button
            className={`tab-btn ${activeTab === "chat" ? "active" : ""}`}
            onClick={() => setActiveTab("chat")}
          >
            💬 Chatbot
          </button>
        </nav>
      </header>

      {/* ── Content ─────────────────────────────────── */}
      <main className="app-content">
        {activeTab === "search" ? <SearchPage /> : <ChatPage />}
      </main>

      {/* ── Footer ──────────────────────────────────── */}
      <footer className="app-footer">
        <p>Search Engine — Projet PFA • IMEDRA SPHERE</p>
      </footer>
    </div>
  );
}

export default App;
