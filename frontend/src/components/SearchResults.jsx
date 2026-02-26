function SearchResults({ results }) {
  if (!results || results.length === 0) return null;

  return (
    <div className="search-results">
      {results.map((result, idx) => (
        <div className="card" key={result.id || idx}>
          <div className="card-header">
            <h3 className="card-title">{result.title}</h3>
            <span className={`card-badge badge-${result.method?.toLowerCase()}`}>
              {result.method}
            </span>
          </div>
          <p className="card-content">{result.content}</p>
          <div className="card-footer">
            <span className="card-category">📁 {result.category}</span>
            <span className="card-score">Score : {result.score}</span>
            {result.bm25_score !== undefined && (
              <span className="card-detail">
                BM25: {result.bm25_score} | Sem: {result.semantic_score}
              </span>
            )}
          </div>
        </div>
      ))}
    </div>
  );
}

export default SearchResults;
