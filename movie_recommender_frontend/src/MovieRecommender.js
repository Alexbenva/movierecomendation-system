import React, { useState } from "react";

// Fallback SVG data URL for missing posters (works offline and matches dark mode theme)
const fallbackPoster = "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='300' height='450' viewBox='0 0 300 450'><rect width='100%' height='100%' fill='%230f172a'/><rect x='10' y='10' width='280' height='430' rx='15' fill='none' stroke='%23334155' stroke-width='2' stroke-dasharray='5 5'/><text x='50%' y='50%' dominant-baseline='middle' text-anchor='middle' font-family='system-ui, -apple-system, sans-serif' font-size='20' font-weight='bold' fill='%2364748b'>No Poster</text></svg>";

function Spinner() {
  return (
    <div className="flex items-center justify-center mt-8">
      <svg className="animate-spin h-8 w-8 text-cyan-500" fill="none" viewBox="0 0 24 24">
        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/>
        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"/>
      </svg>
      <span className="ml-2 text-cyan-700 font-semibold text-lg">Loading…</span>
    </div>
  );
}

export default function MovieRecommender() {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [movie, setMovie] = useState(null);
  const [recommendations, setRecommendations] = useState([]);
  const [error, setError] = useState("");

  // API call
  const handleSearch = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError("");
    setMovie(null);
    setRecommendations([]);
    try {
      const apiBaseUrl = process.env.REACT_APP_API_BASE_URL || "http://127.0.0.1:5000";
      const res = await fetch(`${apiBaseUrl}/api/search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ movie_name: query }),
      });
      if (!res.ok) throw new Error("Movie not found or API error.");
      const data = await res.json();
      setMovie(data.movie || data.searched_movie || null);
      setRecommendations(data.recommendations || []);
    } catch (err) {
      setError(err.message || "Unknown error.");
    }
    setLoading(false);
  };

  const handleRecClick = (title) => {
    setQuery(title);
    handleSearch({ preventDefault: () => {} });
  };

  // Helper to safely split genres
  const splitGenres = (genres) => {
    if (!genres) return [];
    return typeof genres === "string" ? genres.split(" ") : genres;
  };

  const renderPoster = (movieItem, isRec = false) => {
    const hasPoster = movieItem && movieItem.poster && 
                      movieItem.poster !== fallbackPoster && 
                      !movieItem.poster.includes("data:image/svg+xml") &&
                      movieItem.poster !== "/social_credit_poster.jpg" && // handled separately if needed
                      !movieItem.poster.endsWith("No%20Poster");

    const sizeClasses = isRec ? "w-28 h-40 mt-2 text-xs" : "w-44 h-64 text-sm";
    const borderClasses = isRec ? "border-2 border-cyan-900 rounded-lg" : "border-4 border-cyan-900 rounded-xl";
    
    if (hasPoster) {
      return (
        <img
          src={movieItem.poster}
          alt={movieItem.title}
          className={`${sizeClasses} object-cover shadow-lg ${borderClasses}`}
          onError={(e) => {
            e.target.style.display = "none";
            e.target.nextSibling.style.display = "flex";
          }}
        />
      );
    }
    
    // Premium custom gradient poster fallback with title and year
    return (
      <div 
        className={`${sizeClasses} ${borderClasses} bg-gradient-to-br from-slate-950 via-cyan-950 to-blue-950 shadow-lg flex flex-col items-center justify-between p-3 text-center border-cyan-800/40 relative overflow-hidden group`}
      >
        <div className="absolute -inset-10 bg-gradient-to-tr from-cyan-500/5 via-transparent to-blue-500/5 rounded-full blur-2xl group-hover:scale-110 transition-transform duration-500" />
        <div className={`text-cyan-500/40 ${isRec ? 'text-lg mt-1' : 'text-3xl mt-3'} font-bold select-none`}>
          🎬
        </div>
        <div className="z-10 w-full flex flex-col justify-center px-1">
          <span className={`font-bold text-cyan-100/90 leading-tight tracking-wide ${isRec ? 'text-[10px] line-clamp-3' : 'text-sm line-clamp-4'}`}>
            {movieItem ? movieItem.title : "Unknown"}
          </span>
          {(movieItem && movieItem.year) && (
            <span className={`text-cyan-400/70 font-light mt-1 ${isRec ? 'text-[9px]' : 'text-[11px]'}`}>
              {movieItem.year}
            </span>
          )}
        </div>
        <div className={`w-12 h-1 bg-cyan-500/20 rounded ${isRec ? 'mb-1' : 'mb-2'}`} />
      </div>
    );
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900 flex flex-col items-center py-8 px-2">
      <div className="w-full max-w-4xl bg-slate-800/90 shadow-2xl rounded-3xl p-8 backdrop-blur-2xl mt-4 text-white">
        <h1 className="text-4xl font-extrabold text-cyan-400 mb-8 text-center drop-shadow">🎬 Movie Recommender</h1>

        {/* Search Bar */}
        <form className="flex gap-3 justify-center mb-7" onSubmit={handleSearch}>
          <input
            type="text"
            value={query}
            placeholder="Enter a movie name…"
            className="flex-1 max-w-md px-5 py-3 rounded-xl border-2 border-cyan-400/30 bg-slate-700 text-white shadow focus:border-cyan-400 focus:ring focus:ring-cyan-800 text-lg placeholder:text-cyan-200/70"
            onChange={(e) => setQuery(e.target.value)}
            autoFocus
          />
          <button
            type="submit"
            className="bg-gradient-to-r from-cyan-500 to-blue-500 text-white px-8 py-3 rounded-xl font-bold shadow-lg hover:from-cyan-600 hover:to-blue-700 transition-all duration-200"
            disabled={loading}
          >
            Search
          </button>
        </form>

        {loading && <Spinner />}
        {error && (
          <div className="text-red-400 text-center font-semibold mb-4 animate-pulse">
            {error}
          </div>
        )}

        {/* Main Movie Card */}
        {movie && (
          <div className="w-full flex flex-col md:flex-row gap-8 mb-12 items-center bg-slate-900/80 rounded-2xl shadow-lg border border-cyan-900 p-5">
            {renderPoster(movie, false)}
            <div className="flex-1">
              <h2 className="text-3xl font-bold mb-2 flex items-center gap-3">
                {movie.title}
                {movie.year && (
                  <span className="text-cyan-300 text-lg font-light">({movie.year})</span>
                )}
              </h2>
              <div className="flex flex-wrap items-center gap-3 mb-2">
                {splitGenres(movie.genres).map((g, i) => (
                  <span key={g + i} className="bg-cyan-700/70 rounded px-3 py-1 text-xs font-semibold uppercase tracking-wider">
                    {g}
                  </span>
                ))}
                {movie.rating && (
                  <span className="bg-yellow-500/80 text-slate-900 rounded px-2 py-1 text-xs font-bold ml-2">
                    ⭐ {movie.rating}
                  </span>
                )}
              </div>
              <div className="text-cyan-100 mb-3 line-clamp-5">{movie.overview}</div>
              {movie.runtime && (
                <div className="text-cyan-200 text-sm">⏱ {movie.runtime} min</div>
              )}
              {movie.language && (
                <div className="text-cyan-200 text-sm">🌐 {movie.language.toUpperCase()}</div>
              )}
            </div>
          </div>
        )}

        {/* Recommendations */}
        {recommendations.length > 0 && (
          <div className="w-full">
            <h3 className="text-2xl font-bold mb-4 text-cyan-400 text-center tracking-wider">Recommended Movies</h3>
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-7">
              {recommendations.map((rec, idx) => (
                <div
                  key={rec.title + idx}
                  tabIndex={0}
                  className="bg-slate-900/90 rounded-2xl shadow-lg hover:shadow-2xl transition-all transform hover:-translate-y-2 hover:scale-105 cursor-pointer flex flex-col items-center group border border-cyan-700/50 overflow-hidden"
                  onClick={() => handleRecClick(rec.title)}
                  onKeyDown={(e) => e.key === "Enter" && handleRecClick(rec.title)}
                  title="Click to search this movie"
                >
                  <div className="relative w-full flex flex-col items-center">
                    {renderPoster(rec, true)}
                    <div className="absolute bottom-0 w-full bg-gradient-to-t from-slate-900/80 to-transparent opacity-0 group-hover:opacity-100 flex flex-col justify-end text-cyan-100 p-2 transition-all duration-200 text-xs">
                      {splitGenres(rec.genres).slice(0, 2).map((g, i) => (
                        <span key={g + i} className="bg-cyan-700/80 rounded px-1">{g}</span>
                      ))}
                      {rec.rating && (
                        <div className="mb-1 text-yellow-400">⭐ {rec.rating}</div>
                      )}
                      <div className="line-clamp-3">{rec.overview}</div>
                    </div>
                  </div>
                  <div className="mt-2 text-center font-medium text-cyan-200 px-2 truncate w-28">{rec.title}</div>
                  {rec.year && (
                    <div className="text-cyan-400 text-xs mb-2">{rec.year}</div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Footer */}
      <div className="mt-8 text-cyan-700 font-medium text-sm">
        <span>Powered by TMDb/OMDb API • <span className="text-cyan-400">Content-based Movie Recommender</span></span>
      </div>
    </div>
  );
}
