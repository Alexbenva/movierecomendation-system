import joblib
import numpy as np
import pandas as pd
import requests
import os
from typing import List, Dict, Optional
import logging
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

class MovieRecommender:
    def __init__(self, artifacts_path=None):
        """Initialize the recommender system with pre-processed movie dataset."""
        if artifacts_path is None:
            # Resolve path dynamically relative to this file
            current_dir = os.path.dirname(os.path.abspath(__file__))
            artifacts_path = os.path.join(current_dir, 'artifacts')
        
        self.artifacts_path = artifacts_path
        self.setup_logging()
        
        # Lazy loading initialization
        self.tfidf_vectorizer = None
        self.svd_model = None
        self.kmeans_model = None
        self.tfidf_matrix = None
        
        self.load_models()
        self.setup_api_keys()
        
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
    def setup_api_keys(self):
        """Setup API keys from environment variables."""
        self.tmdb_api_key = os.getenv('TMDB_API_KEY')
        self.omdb_api_key = os.getenv('OMDB_API_KEY')
        
        if not self.tmdb_api_key:
            self.logger.warning("TMDB_API_KEY not found in environment variables")
        if not self.omdb_api_key:
            self.logger.warning("OMDB_API_KEY not found in environment variables")
    
    def load_models(self):
        """Load pre-processed movie dataset. ML models (SVD, KMeans) are loaded dynamically if needed."""
        try:
            # We only load the preprocessed dataframe at startup. This takes ~1.5s instead of 9-10 mins.
            self.movies_df = joblib.load(os.path.join(self.artifacts_path, 'movies_preprocessed.pkl'))
            
            if not isinstance(self.movies_df, pd.DataFrame):
                self.movies_df = pd.DataFrame(self.movies_df)
            
            self.logger.info("Dataset loaded successfully! Matrix computations skipped for instant startup.")
            
        except Exception as e:
            self.logger.error(f"Error loading movie dataset: {e}")
            raise
            
    def _lazy_load_ml_models(self):
        """Lazy loads heavy SVD, Vectorizer, and KMeans models only on-demand."""
        if self.kmeans_model is None:
            self.logger.info("Lazy loading SVD and KMeans models...")
            try:
                self.tfidf_vectorizer = joblib.load(os.path.join(self.artifacts_path, 'tfidf_vectorizer.pkl'))
                self.svd_model = joblib.load(os.path.join(self.artifacts_path, 'svd_model.pkl'))
                self.kmeans_model = joblib.load(os.path.join(self.artifacts_path, 'kmeans_model.pkl'))
                
                # Check and build combined features if not present
                if 'combined_features' not in self.movies_df.columns:
                    self.movies_df['combined_features'] = self._create_combined_features()
                
                # Precompute tfidf matrix for predictions
                tfidf_matrix_full = self.tfidf_vectorizer.transform(
                    self.movies_df['combined_features'].fillna('')
                )
                self.tfidf_matrix = self.svd_model.transform(tfidf_matrix_full)
                self.logger.info("Machine learning models lazy-loaded successfully!")
            except Exception as e:
                self.logger.error(f"Error loading heavy ML models dynamically: {e}")
    
    def _create_combined_features(self) -> pd.Series:
        """Create combined features from available columns."""
        features_parts = []
        for col in ['overview', 'genres', 'keywords']:
            features_parts.append(self.movies_df[col].fillna('') if col in self.movies_df.columns else pd.Series([''] * len(self.movies_df)))
        combined = features_parts[0]
        for part in features_parts[1:]:
            combined = combined + ' ' + part
        return combined
    
    @lru_cache(maxsize=100)
    def search_movie_tmdb(self, movie_name: str) -> Optional[Dict]:
        """Search for a movie (or TV show fallback) in TMDB API with caching. Uses HTTP to bypass SSL issues."""
        if not self.tmdb_api_key:
            return None
        
        # We try movie search first, and fallback to tv search if no movie results are found
        search_types = [
            ("movie", "http://api.themoviedb.org/3/search/movie", False),
            ("movie", "https://api.themoviedb.org/3/search/movie", True),
            ("tv", "http://api.themoviedb.org/3/search/tv", False),
            ("tv", "https://api.themoviedb.org/3/search/tv", True)
        ]
        
        params = {'api_key': self.tmdb_api_key, 'query': movie_name, 'language': 'en-US', 'page': 1}
        
        best_result = None
        
        for media_type, url, use_ssl in search_types:
            try:
                response = requests.get(url, params=params, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if data.get('results'):
                        # Iterate through results to find the first one with a poster
                        results = data['results']
                        item_with_poster = None
                        for res in results[:3]: # check top 3 results
                            if res.get('poster_path'):
                                item_with_poster = res
                                break
                        
                        # Fallback to the first result if none have a poster
                        item = item_with_poster or results[0]
                        
                        if media_type == "tv":
                            details = self._get_tmdb_tv_details(item['id'], use_ssl=use_ssl)
                        else:
                            details = self._get_tmdb_movie_details(item['id'], use_ssl=use_ssl)
                            
                        if details:
                            # If this result has a poster, return it immediately!
                            if details.get('poster_path') or details.get('poster'):
                                return details
                            # Otherwise, save it as a backup and check other media types
                            if not best_result:
                                best_result = details
            except requests.exceptions.RequestException as e:
                self.logger.warning(f"TMDB {media_type} search failed on {url} (SSL={use_ssl}): {e}. Trying fallback...")
                continue
                
        # If no result had a poster, return the first one we found
        return best_result
    
    def _get_tmdb_movie_details(self, movie_id: int, use_ssl: bool = False) -> Optional[Dict]:
        """Get detailed movie information from TMDB."""
        protocol = "https" if use_ssl else "http"
        detail_url = f"{protocol}://api.themoviedb.org/3/movie/{movie_id}"
        detail_params = {'api_key': self.tmdb_api_key, 'language': 'en-US'}
        
        try:
            detail_response = requests.get(detail_url, params=detail_params, timeout=10)
            if detail_response.status_code == 200:
                detailed_movie = detail_response.json()
                genres = ' '.join([g['name'] for g in detailed_movie.get('genres', [])])
                
                raw_poster = detailed_movie.get('poster_path', '')
                poster_url = raw_poster
                if raw_poster and isinstance(raw_poster, str) and raw_poster.startswith('/'):
                    poster_url = f"https://image.tmdb.org/t/p/w500{raw_poster}"
                
                return {
                    'title': detailed_movie.get('title', ''),
                    'overview': detailed_movie.get('overview', ''),
                    'genres': genres,
                    'release_date': detailed_movie.get('release_date', ''),
                    'vote_average': detailed_movie.get('vote_average', 0),
                    'poster_path': poster_url,
                    'tmdb_id': movie_id,
                    'source': 'TMDB'
                }
            return None
        except requests.exceptions.RequestException as e:
            self.logger.error(f"TMDB details API error on {detail_url}: {e}")
            # Fallback
            alt_protocol = "http" if use_ssl else "https"
            alt_url = f"{alt_protocol}://api.themoviedb.org/3/movie/{movie_id}"
            try:
                detail_response = requests.get(alt_url, params=detail_params, timeout=10)
                if detail_response.status_code == 200:
                    detailed_movie = detail_response.json()
                    genres = ' '.join([g['name'] for g in detailed_movie.get('genres', [])])
                    raw_poster = detailed_movie.get('poster_path', '')
                    poster_url = raw_poster
                    if raw_poster and isinstance(raw_poster, str) and raw_poster.startswith('/'):
                        poster_url = f"https://image.tmdb.org/t/p/w500{raw_poster}"
                    return {
                        'title': detailed_movie.get('title', ''),
                        'overview': detailed_movie.get('overview', ''),
                        'genres': genres,
                        'release_date': detailed_movie.get('release_date', ''),
                        'vote_average': detailed_movie.get('vote_average', 0),
                        'poster_path': poster_url,
                        'tmdb_id': movie_id,
                        'source': 'TMDB'
                    }
            except Exception as alt_err:
                self.logger.error(f"Fallback TMDB details API error: {alt_err}")
            return None

    def _get_tmdb_tv_details(self, tv_id: int, use_ssl: bool = False) -> Optional[Dict]:
        """Get detailed TV show information from TMDB."""
        protocol = "https" if use_ssl else "http"
        detail_url = f"{protocol}://api.themoviedb.org/3/tv/{tv_id}"
        detail_params = {'api_key': self.tmdb_api_key, 'language': 'en-US'}
        
        try:
            detail_response = requests.get(detail_url, params=detail_params, timeout=10)
            if detail_response.status_code == 200:
                detailed_tv = detail_response.json()
                genres = ' '.join([g['name'] for g in detailed_tv.get('genres', [])])
                
                raw_poster = detailed_tv.get('poster_path', '')
                poster_url = raw_poster
                if raw_poster and isinstance(raw_poster, str) and raw_poster.startswith('/'):
                    poster_url = f"https://image.tmdb.org/t/p/w500{raw_poster}"
                
                return {
                    'title': detailed_tv.get('name', ''),
                    'overview': detailed_tv.get('overview', ''),
                    'genres': genres,
                    'release_date': detailed_tv.get('first_air_date', ''),
                    'vote_average': detailed_tv.get('vote_average', 0),
                    'poster_path': poster_url,
                    'tmdb_id': tv_id,
                    'source': 'TMDB_TV'
                }
            return None
        except requests.exceptions.RequestException as e:
            self.logger.error(f"TMDB TV details API error on {detail_url}: {e}")
            alt_protocol = "http" if use_ssl else "https"
            alt_url = f"{alt_protocol}://api.themoviedb.org/3/tv/{tv_id}"
            try:
                detail_response = requests.get(alt_url, params=detail_params, timeout=10)
                if detail_response.status_code == 200:
                    detailed_tv = detail_response.json()
                    genres = ' '.join([g['name'] for g in detailed_tv.get('genres', [])])
                    raw_poster = detailed_tv.get('poster_path', '')
                    poster_url = raw_poster
                    if raw_poster and isinstance(raw_poster, str) and raw_poster.startswith('/'):
                        poster_url = f"https://image.tmdb.org/t/p/w500{raw_poster}"
                    return {
                        'title': detailed_tv.get('name', ''),
                        'overview': detailed_tv.get('overview', ''),
                        'genres': genres,
                        'release_date': detailed_tv.get('first_air_date', ''),
                        'vote_average': detailed_tv.get('vote_average', 0),
                        'poster_path': poster_url,
                        'tmdb_id': tv_id,
                        'source': 'TMDB_TV'
                    }
            except Exception as alt_err:
                self.logger.error(f"Fallback TMDB TV details API error: {alt_err}")
            return None
    
    @lru_cache(maxsize=100)
    def search_movie_omdb(self, movie_name: str) -> Optional[Dict]:
        """Search for a movie in OMDB API as fallback with caching."""
        if not self.omdb_api_key:
            return None
        try:
            url = "http://www.omdbapi.com/"
            params = {'apikey': self.omdb_api_key, 't': movie_name, 'type': 'movie', 'plot': 'full'}
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get('Response') == 'True':
                    return {
                        'title': data.get('Title', movie_name),
                        'overview': data.get('Plot', ''),
                        'genres': data.get('Genre', '').replace(', ', ' '),
                        'release_date': data.get('Year', ''),
                        'vote_average': self._parse_imdb_rating(data.get('imdbRating', '0')),
                        'poster_path': data.get('Poster', ''),
                        'imdb_id': data.get('imdbID', ''),
                        'source': 'OMDB'
                    }
            return None
        except requests.exceptions.RequestException as e:
            self.logger.error(f"OMDB API error: {e}")
            return None
    
    def _parse_imdb_rating(self, rating_str: str) -> float:
        try:
            return float(rating_str) if rating_str != 'N/A' else 0.0
        except (ValueError, TypeError):
            return 0.0
    
    def find_movie_in_dataset(self, movie_name: str) -> Optional[int]:
        """Check if movie exists in the dataset and return its index."""
        movie_name_lower = movie_name.lower().strip()
        exact_mask = self.movies_df['title'].str.lower().str.strip() == movie_name_lower
        if exact_mask.any():
            return self.movies_df[exact_mask].index[0]
        partial_mask = self.movies_df['title'].str.lower().str.contains(movie_name_lower, na=False, regex=False)
        if partial_mask.any():
            return self.movies_df[partial_mask].index[0]
        return None
    
    def recommend_for_existing_movie(self, movie_idx: int, n_recommendations: int = 10) -> List[Dict]:
        """Recommend movies using precomputed KMeans cluster column in the dataset (instant retrieval)."""
        try:
            if 'cluster' in self.movies_df.columns:
                movie_cluster = self.movies_df.iloc[movie_idx]['cluster']
                cluster_movies = self.movies_df[self.movies_df['cluster'] == movie_cluster].drop(
                    self.movies_df.index[movie_idx], errors='ignore'
                )
            else:
                # Fallback: lazy load KMeans model and predict
                self._lazy_load_ml_models()
                if self.kmeans_model is not None and hasattr(self.kmeans_model, 'labels_'):
                    movie_cluster = self.kmeans_model.labels_[movie_idx]
                    cluster_movies = self.movies_df[self.kmeans_model.labels_ == movie_cluster].drop(
                        self.movies_df.index[movie_idx], errors='ignore'
                    )
                else:
                    self.logger.warning("Cluster column and KMeans labels unavailable. Falling back to popular movies.")
                    return self.get_popular_movies(n_recommendations)

            rating_col = 'vote_average' if 'vote_average' in cluster_movies.columns else ('imdb_rating' if 'imdb_rating' in cluster_movies.columns else None)
            
            if rating_col:
                top_movies = cluster_movies.nlargest(n_recommendations, rating_col)
            else:
                top_movies = cluster_movies.head(n_recommendations)

            recommendations = []
            for _, movie in top_movies.iterrows():
                # Extract year
                rel_date = movie.get('release_date', '')
                year = ''
                if rel_date and isinstance(rel_date, str):
                    year = rel_date[:4]
                elif 'year' in movie:
                    year = str(movie['year'])

                # Format poster path
                raw_poster = movie.get('poster_path', '')
                poster_url = raw_poster
                if raw_poster and isinstance(raw_poster, str) and raw_poster.startswith('/'):
                    poster_url = f"https://image.tmdb.org/t/p/w500{raw_poster}"

                vote_avg = float(movie.get('vote_average', movie.get('imdb_rating', 0)))

                recommendations.append({
                    'title': movie.get('title', 'Unknown'),
                    'overview': movie.get('overview', ''),
                    'genres': movie.get('genres', ''),
                    'release_date': rel_date,
                    'year': year,
                    'vote_average': vote_avg,
                    'rating': vote_avg,
                    'poster_path': poster_url,
                    'poster': poster_url,
                    'similarity_score': 0.0,
                    'recommendation_method': 'cluster_based'
                })
            return recommendations

        except Exception as e:
            self.logger.error(f"Cluster-based recommendation failed: {e}")
            return self.get_popular_movies(n_recommendations)
    
    def get_popular_movies(self, n_movies: int = 10) -> List[Dict]:
        """Get popular movies as fallback recommendations."""
        rating_col = 'vote_average' if 'vote_average' in self.movies_df.columns else ('imdb_rating' if 'imdb_rating' in self.movies_df.columns else None)
        
        if rating_col and 'vote_count' in self.movies_df.columns:
            popular_movies = self.movies_df.nlargest(n_movies * 2, rating_col)
            popular_movies = popular_movies.nlargest(n_movies, 'vote_count')
        elif rating_col:
            popular_movies = self.movies_df.nlargest(n_movies, rating_col)
        else:
            popular_movies = self.movies_df.head(n_movies)
            
        recommendations = []
        for _, movie in popular_movies.iterrows():
            # Extract year
            rel_date = movie.get('release_date', '')
            year = ''
            if rel_date and isinstance(rel_date, str):
                year = rel_date[:4]
            elif 'year' in movie:
                year = str(movie['year'])

            # Format poster path
            raw_poster = movie.get('poster_path', '')
            poster_url = raw_poster
            if raw_poster and isinstance(raw_poster, str) and raw_poster.startswith('/'):
                poster_url = f"https://image.tmdb.org/t/p/w500{raw_poster}"

            vote_avg = float(movie.get('vote_average', movie.get('imdb_rating', 0)))

            recommendations.append({
                'title': movie.get('title', 'Unknown'),
                'overview': movie.get('overview', ''),
                'genres': movie.get('genres', ''),
                'release_date': rel_date,
                'year': year,
                'vote_average': vote_avg,
                'rating': vote_avg,
                'poster_path': poster_url,
                'poster': poster_url,
                'similarity_score': 0.0,
                'recommendation_method': 'popular'
            })
        return recommendations
    
    def _enrich_movie_with_poster(self, movie: Dict) -> Dict:
        """Helper to fetch poster, year, and details for a movie from TMDB/OMDB dynamically."""
        title = movie.get('title')
        if not title or title == 'Unknown':
            return movie
        
        # Hardcoded local fallback poster for the unindexed short film "Social Credit: In the Search of the Devil"
        if "social credit" in title.lower() and "devil" in title.lower():
            movie['poster'] = '/social_credit_poster.jpg'
            movie['poster_path'] = '/social_credit_poster.jpg'
            movie['year'] = '2022'
            movie['release_date'] = '2022-01-08'
            movie['overview'] = 'A 2022 comedy/parody science fiction short film about the Chinese Communist Social Credit system in a western setting.'
            return movie
        
        # If it already has a valid absolute poster URL and a year, skip API query
        if movie.get('poster') and movie['poster'].startswith('http') and movie.get('year'):
            return movie
            
        # Try fetching details from TMDB API (HTTP) first, fallback to OMDB API
        info = self.search_movie_tmdb(title) or self.search_movie_omdb(title)
        if info:
            poster_url = info.get('poster') or info.get('poster_path') or ''
            if poster_url:
                movie['poster'] = poster_url
                movie['poster_path'] = poster_url
            if not movie.get('release_date') and info.get('release_date'):
                movie['release_date'] = info.get('release_date')
            
            # Derive year
            rel_date = movie.get('release_date', '') or info.get('release_date', '')
            if rel_date and isinstance(rel_date, str) and len(rel_date) >= 4:
                movie['year'] = rel_date[:4]
                
            if (not movie.get('overview') or len(movie['overview']) < 5) and info.get('overview'):
                movie['overview'] = info.get('overview')
        return movie

    def get_recommendations(
        self,
        movie_name: str,
        n_recommendations: int = 10,
        preference_genres: Optional[List[str]] = None
    ) -> Dict:
        """Main method to get movie recommendations. Standardized payload compatibility for React frontend."""
        preference_genres = preference_genres or []
        result = {'status': 'success', 'searched_movie': None, 'recommendations': [], 'message': ''}
        
        movie_idx = self.find_movie_in_dataset(movie_name)
        if movie_idx is not None:
            movie = self.movies_df.iloc[movie_idx]
            
            # Extract year
            rel_date = movie.get('release_date', '')
            year = ''
            if rel_date and isinstance(rel_date, str):
                year = rel_date[:4]
            elif 'year' in movie:
                year = str(movie['year'])

            # Format poster path
            raw_poster = movie.get('poster_path', '')
            poster_url = raw_poster
            if raw_poster and isinstance(raw_poster, str) and raw_poster.startswith('/'):
                poster_url = f"https://image.tmdb.org/t/p/w500{raw_poster}"

            vote_avg = float(movie.get('vote_average', movie.get('imdb_rating', 0)))

            # Populate keys expected by BOTH backend and React frontend
            result['searched_movie'] = {
                'title': movie.get('title', movie_name),
                'overview': movie.get('overview', ''),
                'genres': movie.get('genres', ''),
                'release_date': rel_date,
                'year': year,
                'vote_average': vote_avg,
                'rating': vote_avg,
                'poster_path': poster_url,
                'poster': poster_url,
                'source': 'dataset'
            }
            recs = self.recommend_for_existing_movie(movie_idx, n_recommendations * 2)
            result['message'] = 'Movie found in dataset'
        else:
            movie_info = self.search_movie_tmdb(movie_name) or self.search_movie_omdb(movie_name)
            if movie_info:
                # Standardize API fields for frontend key compatibility
                rel_date = movie_info.get('release_date', '')
                year = ''
                if rel_date and isinstance(rel_date, str):
                    year = rel_date[:4]
                
                raw_poster = movie_info.get('poster_path', '')
                poster_url = raw_poster
                if raw_poster and isinstance(raw_poster, str) and raw_poster.startswith('/'):
                    poster_url = f"https://image.tmdb.org/t/p/w500{raw_poster}"

                vote_avg = float(movie_info.get('vote_average', 0))

                standardized_info = {
                    'title': movie_info.get('title', ''),
                    'overview': movie_info.get('overview', ''),
                    'genres': movie_info.get('genres', ''),
                    'release_date': rel_date,
                    'year': year,
                    'vote_average': vote_avg,
                    'rating': vote_avg,
                    'poster_path': poster_url,
                    'poster': poster_url,
                    'source': movie_info.get('source', 'API')
                }
                
                result['searched_movie'] = standardized_info
                recs = self.get_popular_movies(n_recommendations * 2)
                result['message'] = f'Movie found via {movie_info["source"]} API'
            else:
                result['status'] = 'not_found'
                result['message'] = f'Movie "{movie_name}" not found'
                recs = self.get_popular_movies(n_recommendations)

        if preference_genres:
            filtered_recs = [rec for rec in recs if any(
                genre.lower() in rec.get('genres', '').lower() for genre in preference_genres)]
            recs = filtered_recs if filtered_recs else recs

        # Limit recommendations count
        recs_to_return = recs[:n_recommendations]

        # Enrich recommendations in parallel to retrieve movie posters and years
        with ThreadPoolExecutor(max_workers=len(recs_to_return)) as executor:
            recs_to_return = list(executor.map(self._enrich_movie_with_poster, recs_to_return))

        # Enrich searched movie as well if it has no poster
        if result['searched_movie']:
            result['searched_movie'] = self._enrich_movie_with_poster(result['searched_movie'])

        result['recommendations'] = recs_to_return
        return result

# Example usage
if __name__ == "__main__":
    os.environ['TMDB_API_KEY'] = '76e5893766d37f3029455900d4af1cc1'
    os.environ['OMDB_API_KEY'] = '2ee5f601'
    
    import time
    t0 = time.time()
    recommender = MovieRecommender()
    print(f"Recommender system initialized in {time.time() - t0:.2f} seconds!")
    
    test_movies = ["Inception", "The Matrix", "Toy Story", "Blackstone", "Social Credit: In the Search of the Devil"]
    
    for movie in test_movies:
        print(f"\n{'='*50}")
        print(f"Searching for: {movie}")
        print('='*50)
        
        t_start = time.time()
        results = recommender.get_recommendations(movie, n_recommendations=5)
        print(f"Recommending completed in {time.time() - t_start:.4f} seconds.")
        print(f"Status: {results['status']}")
        print(f"Message: {results['message']}")
        
        if results['searched_movie']:
            print(f"\nSearched Movie Details:")
            print(f"  Title: {results['searched_movie']['title']}")
            print(f"  Source: {results['searched_movie'].get('source', 'N/A')}")
            print(f"  Genres: {results['searched_movie'].get('genres', 'N/A')}")
            print(f"  Year: {results['searched_movie'].get('year', 'N/A')}")
            print(f"  Rating: {results['searched_movie'].get('rating', 'N/A')}")
            print(f"  Poster URL: {results['searched_movie'].get('poster', 'N/A')}")
        
        print(f"\nTop 5 Recommendations:")
        for i, rec in enumerate(results['recommendations'], 1):
            print(f"  {i}. {rec['title']} (Year: {rec['year']}, Rating: {rec['rating']:.1f}, Method: {rec['recommendation_method']})")
            print(f"     Poster: {rec.get('poster')}")
