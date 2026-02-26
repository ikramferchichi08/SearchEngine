import { createContext, useContext, useState, useEffect } from "react";

const AppContext = createContext();

/**
 * AppProvider — Fournit un état global React pour :
 *   - Persistance des résultats de recherche entre les onglets
 *   - Persistance de l'historique du chatbot via localStorage
 *   - Méthode de recherche sélectionnée
 */
export function AppProvider({ children }) {
  // ── État de recherche (persiste entre les changements d'onglet) ─────────
  const [searchResults, setSearchResults] = useState([]);
  const [searchInfo, setSearchInfo] = useState(null);
  const [searchMethod, setSearchMethod] = useState("hybrid");
  const [searchPage, setSearchPage] = useState(1);

  // ── État du chatbot (persiste via localStorage) ─────────────────────────
  const [chatMessages, setChatMessages] = useState(() => {
    try {
      const saved = localStorage.getItem("chatHistory");
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      // localStorage indisponible ou données corrompues
    }
    return [
      {
        role: "bot",
        text: "Bonjour ! Je suis votre assistant de recherche. Posez-moi une question sur les documents disponibles.",
      },
    ];
  });

  // ── Sauvegarder le chat dans localStorage à chaque modification ─────────
  useEffect(() => {
    try {
      localStorage.setItem("chatHistory", JSON.stringify(chatMessages));
    } catch {
      // localStorage plein ou indisponible
    }
  }, [chatMessages]);

  const clearChat = () => {
    setChatMessages([
      {
        role: "bot",
        text: "Bonjour ! Je suis votre assistant de recherche. Posez-moi une question sur les documents disponibles.",
      },
    ]);
  };

  return (
    <AppContext.Provider
      value={{
        // Recherche
        searchResults,
        setSearchResults,
        searchInfo,
        setSearchInfo,
        searchMethod,
        setSearchMethod,
        searchPage,
        setSearchPage,
        // Chat
        chatMessages,
        setChatMessages,
        clearChat,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useAppContext() {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error("useAppContext must be used within AppProvider");
  return ctx;
}
