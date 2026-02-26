function ChatBubble({ role, text }) {
  return (
    <div className={`chat-bubble ${role}`}>
      <div className="bubble-header">
        {role === "bot" ? "🤖 Assistant" : "👤 Vous"}
      </div>
      <div className="bubble-text">
        {text.split("\n").map((line, i) => (
          <span key={i}>
            {line}
            <br />
          </span>
        ))}
      </div>
    </div>
  );
}

export default ChatBubble;
