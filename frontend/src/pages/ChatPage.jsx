import { useState, useRef, useEffect } from "react";
import { useAppContext } from "../context/AppContext";
import ChatBubble from "../components/ChatBubble";
import API_BASE_URL from "../config";

function ChatPage() {
  const { chatMessages, setChatMessages, clearChat } = useAppContext();
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const chatEndRef = useRef(null);

  // Auto-scroll vers le bas
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatMessages]);

  const handleSend = async () => {
    if (!input.trim() || loading) return;

    const userMessage = input.trim();
    setInput("");
    setChatMessages((prev) => [...prev, { role: "user", text: userMessage }]);
    setLoading(true);

    try {
      const response = await fetch(`${API_BASE_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: userMessage }),
      });

      if (!response.ok) throw new Error("Erreur serveur");
      const data = await response.json();

      // Construire le message du bot avec les sources
      let botText = data.answer;
      if (data.sources && data.sources.length > 0) {
        botText += "\n\n📚 **Sources :**\n";
        data.sources.forEach((src) => {
          botText += `• ${src.title} (score: ${src.score})\n`;
        });
      }

      setChatMessages((prev) => [...prev, { role: "bot", text: botText }]);
    } catch {
      setChatMessages((prev) => [
        ...prev,
        {
          role: "bot",
          text: "❌ Erreur : impossible de contacter le serveur. Vérifiez que le backend est lancé.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="chat-page">
      <div className="chat-container">
        {/* ── Chat Header with Clear Button ──── */}
        <div className="chat-header">
          <span>💬 Assistant RAG</span>
          <button className="clear-chat-btn" onClick={clearChat} title="Effacer l'historique">
            🗑️ Effacer
          </button>
        </div>

        <div className="chat-messages">
          {chatMessages.map((msg, idx) => (
            <ChatBubble key={idx} role={msg.role} text={msg.text} />
          ))}
          {loading && (
            <div className="chat-bubble bot">
              <div className="typing-indicator">
                <span></span><span></span><span></span>
              </div>
            </div>
          )}
          <div ref={chatEndRef} />
        </div>

        <div className="chat-input-area">
          <input
            type="text"
            className="chat-input"
            placeholder="Posez votre question..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={loading}
          />
          <button
            className="chat-send-btn"
            onClick={handleSend}
            disabled={loading || !input.trim()}
          >
            Envoyer
          </button>
        </div>
      </div>
    </div>
  );
}

export default ChatPage;
