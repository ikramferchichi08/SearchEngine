import { useState } from "react";
import { useAppContext } from "../context/AppContext";
import SearchBar from "../components/SearchBar";
import SearchResults from "../components/SearchResults";
import API_BASE_URL from "../config";

function SearchPage() {
  const {
    searchResults, setSearchResults,
    searchInfo, setSearchInfo,
    searchMethod, setSearchMethod,
    searchPage, setSearchPage,
  } = useAppContext();

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [hasMore, setHasMore] = useState(false);
  const PAGE_SIZE = 5;

  const fetchResults = async (query, page = 1) => {
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    if (page === 1) {
      setSearchResults([]);
      setSearchInfo(null);
    }

    try {
      const url = `${API_BASE_URL}/search?q=${encodeURIComponent(query)}&method=${searchMethod}&page=${page}&page_size=${PAGE_SIZE}`;
      const response = await fetch(url);
      if (!response.ok) throw new Error("Erreur serveur");
      const data = await response.json();

      if (page === 1) {
        setSearchResults(data.results);
      } else {
        setSearchResults((prev) => [...prev, ...data.results]);
      }

      setSearchInfo({
        query: data.query,
        method: data.method,
        count: data.total_results,
      });
      setHasMore(data.has_more);
      setSearchPage(page);
    } catch (err) {
      setError("Impossible de contacter le serveur. Vérifiez que le backend est lancé.");
    } finally {
      setLoading(false);
    }
  };

  const handleSearch = (query) => fetchResults(query, 1);

  const handleLoadMore = () => {
    if (searchInfo?.query) {
      fetchResults(searchInfo.query, searchPage + 1);
    }
  };

  return (
    <div className="search-page">
      {/* ── Method Selector ─────────────────────── */}
      <div className="method-selector">
        <label>Méthode :</label>
        {["hybrid", "semantic", "tfidf"].map((m) => (
          <button
            key={m}
            className={`method-btn ${searchMethod === m ? "active" : ""}`}
            onClick={() => setSearchMethod(m)}
          >
            {m === "hybrid" ? "🔗 Hybride" : m === "semantic" ? "🧠 Sémantique" : "📊 TF-IDF"}
          </button>
        ))}
      </div>

      {/* ── Search Bar ──────────────────────────── */}
      <SearchBar onSearch={handleSearch} loading={loading} />

      {/* ── Status Messages ─────────────────────── */}
      {loading && searchResults.length === 0 && <p className="status-message">Recherche en cours...</p>}
      {error && <p className="error-message">{error}</p>}
      {searchInfo && !loading && (
        <p className="status-message">
          {searchInfo.count} résultat(s) pour « {searchInfo.query} » — méthode : {searchInfo.method}
        </p>
      )}
      {searchInfo && searchInfo.count === 0 && !loading && (
        <p className="no-results">Aucun résultat trouvé. Essayez une autre requête.</p>
      )}

      {/* ── Results ─────────────────────────────── */}
      <SearchResults results={searchResults} />

      {/* ── Pagination ──────────────────────────── */}
      {hasMore && !loading && (
        <div style={{ textAlign: "center", marginTop: "1rem" }}>
          <button className="search-btn" onClick={handleLoadMore}>
            Charger plus de résultats
          </button>
        </div>
      )}
      {loading && searchResults.length > 0 && <p className="status-message">Chargement...</p>}
    </div>
  );
}

export default SearchPage;
