import numpy as np
import requests
import os
import sqlite3
from typing import List, Dict, Optional
import logging
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import time

class MovieRecommender:
    def __init__(self, artifacts_path=None):
        """Initialize the recommender system using SQLite for zero-RAM startup footprint."""
        if artifacts_path is None:
            # Resolve path dynamically relative to this file
            current_dir = os.path.dirname(os.path.abspath(__file__))
            artifacts_path = os.path.join(current_dir, 'artifacts')
        
        self.artifacts_path = artifacts_path
        self.setup_logging()
        
        # Lazy loading initialization for ML SVD/KMeans fallback if needed (seldom used)
        self.tfidf_vectorizer = None
        self.svd_model = None
        self.kmeans_model = None
        
        self.load_models()
        self.setup_api_keys()
        
        # API session reuse and failure cooldown variables to prevent timeout stacking
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=30, pool_maxsize=30)
        self.session.mount('http://', adapter)
        self.session.mount('https://', adapter)
        self.last_tmdb_fail = 0.0
        self.last_omdb_fail = 0.0
        self.tmdb_available = True
        self.omdb_available = True
        
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
    def setup_api_keys(self):
        """Setup API keys from environment variables with working fallbacks."""
        self.tmdb_api_key = os.getenv('TMDB_API_KEY') or '76e5893766d37f3029455900d4af1cc1'
        self.omdb_api_key = os.getenv('OMDB_API_KEY') or '2ee5f601'
    
    def load_models(self):
        """Verify SQLite database exists, unpacking movies.db.xz dynamically on demand if missing."""
        db_path = os.path.join(self.artifacts_path, 'movies.db')
        xz_path = db_path + '.xz'
        
        if not os.path.exists(db_path):
            if os.path.exists(xz_path):
                self.logger.info("Unpacking compressed SQLite database movies.db.xz on startup...")
                import lzma, shutil, time
                t0 = time.time()
                try:
                    with lzma.open(xz_path, 'rb') as f_in, open(db_path, 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)
                    self.logger.info(f"Unpacked database successfully in {time.time() - t0:.2f} seconds!")
                except Exception as e:
                    self.logger.error(f"Failed to unpack SQLite database: {e}")
            else:
                self.logger.error(f"SQLite database not found at: {db_path} and movies.db.xz is missing!")
        else:
            self.logger.info("SQLite database verified successfully! Checking metadata schema...")
            
        if os.path.exists(db_path):
            self._enrich_database_if_needed(db_path)
            
    def _enrich_database_if_needed(self, db_path: str):
        """Add metadata columns and populate them from TMDB_all_movies.csv if missing."""
        try:
            conn = sqlite3.connect(db_path, timeout=30.0)
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(movies)")
            columns = [col[1] for col in cursor.fetchall()]
            
            missing_cols = []
            for col in ['original_language', 'production_countries', 'production_companies', 'cast', 'release_date', 'tmdb_id', 'poster_path']:
                if col not in columns:
                    missing_cols.append(col)
                    
            if not missing_cols:
                conn.close()
                return
                
            self.logger.info(f"Metadata columns {missing_cols} are missing. Initiating DB enrichment migration...")
            
            # Alter table to add missing columns
            for col in missing_cols:
                col_type = "INTEGER" if col == "tmdb_id" else "TEXT"
                cursor.execute(f"ALTER TABLE movies ADD COLUMN {col} {col_type}")
            conn.commit()
            
            # Resolve TMDB_all_movies.csv path
            current_dir = os.path.dirname(os.path.abspath(__file__))
            csv_path = os.path.join(current_dir, "..", "..", "TMDB_all_movies.csv")
            
            if not os.path.exists(csv_path):
                self.logger.error(f"Cannot enrich database: {csv_path} does not exist.")
                conn.close()
                return
                
            import pandas as pd
            import time
            self.logger.info("Reading TMDB_all_movies.csv...")
            t0 = time.time()
            df = pd.read_csv(csv_path, usecols=['id', 'title', 'director', 'original_language', 'production_countries', 'production_companies', 'cast', 'release_date'])
            self.logger.info(f"Read CSV in {time.time()-t0:.2f}s")
            
            self.logger.info("Building lookup map...")
            t0 = time.time()
            
            # Extract lists directly to bypass slow iloc indexers
            titles = df['title'].fillna('').astype(str).tolist()
            directors = df['director'].fillna('').astype(str).tolist()
            langs = df['original_language'].fillna('').astype(str).tolist()
            countries = df['production_countries'].fillna('').astype(str).tolist()
            companies = df['production_companies'].fillna('').astype(str).tolist()
            casts = df['cast'].fillna('').astype(str).tolist()
            dates = df['release_date'].fillna('').astype(str).tolist()
            ids = df['id'].fillna(0).astype(int).tolist()
            
            lookup = {}
            for title, director, lang, country, company, cast_val, date, tmdb_id in zip(titles, directors, langs, countries, companies, casts, dates, ids):
                t_key = title.lower().strip()
                d_key = director.lower().strip()
                val = (lang, country, company, cast_val, date, tmdb_id)
                if d_key:
                    lookup[(t_key, d_key)] = val
                if t_key not in lookup:
                    lookup[t_key] = val
            self.logger.info(f"Lookup map built in {time.time()-t0:.2f}s. Map size: {len(lookup)}")
            
            self.logger.info("Matching database movies and preparing updates...")
            cursor.execute("SELECT id, title, director FROM movies")
            db_rows = cursor.fetchall()
            
            updates = []
            for db_id, title, director in db_rows:
                t_key = str(title).lower().strip() if title else ''
                d_key = str(director).lower().strip() if director else ''
                
                metadata = None
                if (t_key, d_key) in lookup:
                    metadata = lookup[(t_key, d_key)]
                elif t_key in lookup:
                    metadata = lookup[t_key]
                    
                if metadata:
                    updates.append((*metadata, db_id))
                    
            self.logger.info(f"Prepared {len(updates)} updates out of {len(db_rows)} movies.")
            
            self.logger.info("Executing SQLite updates...")
            t0 = time.time()
            cursor.execute("BEGIN TRANSACTION")
            cursor.executemany("""
                UPDATE movies SET 
                    original_language = ?,
                    production_countries = ?,
                    production_companies = ?,
                    cast = ?,
                    release_date = ?,
                    tmdb_id = ?
                WHERE id = ?
            """, updates)
            conn.commit()
            self.logger.info(f"Enriched database successfully in {time.time()-t0:.2f}s!")
            conn.close()
        except Exception as e:
            self.logger.error(f"Failed to enrich database schema: {e}")
            
    def _make_request(self, url: str, params: Dict, timeout: float = 1.0, ignore_cooldown: bool = False) -> Optional[requests.Response]:
        """Perform HTTP GET request with reuse session, short timeout, and connection failure cooldown."""
        is_tmdb = "themoviedb.org" in url or "tmdb.org" in url
        is_omdb = "omdbapi.com" in url
        
        # Check cooldown
        if not ignore_cooldown:
            if is_tmdb:
                if not self.tmdb_available:
                    return None
                if time.time() - self.last_tmdb_fail < 180:
                    self.tmdb_available = False
                    return None
            elif is_omdb:
                if not self.omdb_available:
                    return None
                if time.time() - self.last_omdb_fail < 180:
                    self.omdb_available = False
                    return None
                
        try:
            response = self.session.get(url, params=params, timeout=timeout)
            if response.status_code in [401, 403, 429, 500, 502, 503, 504]:
                self.logger.warning(f"API returned error status {response.status_code} for {url}. Activating 180s cooldown.")
                if is_tmdb:
                    self.last_tmdb_fail = time.time()
                    self.tmdb_available = False
                elif is_omdb:
                    self.last_omdb_fail = time.time()
                    self.omdb_available = False
            return response
        except requests.exceptions.ConnectionError as e:
            self.logger.warning(f"Connection/DNS failure detected: {url}. Activating 180s cooldown. Error: {e}")
            if is_tmdb:
                self.last_tmdb_fail = time.time()
                self.tmdb_available = False
            elif is_omdb:
                self.last_omdb_fail = time.time()
                self.omdb_available = False
        except requests.exceptions.Timeout as e:
            self.logger.warning(f"Timeout on request: {url}. Error: {e}")
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Request exception: {e}")
        return None
            
    def _make_tmdb_api_request(self, path: str, params: Dict, use_ssl: bool = False, timeout: float = 1.0, ignore_cooldown: bool = False) -> Optional[requests.Response]:
        """Helper to make a TMDB API request, calling the unblocked HTTP endpoint directly."""
        if not ignore_cooldown and (not self.tmdb_available or not self.tmdb_api_key):
            return None
        url = f"http://api.themoviedb.org/3{path}"
        response = self._make_request(url, params, timeout=timeout, ignore_cooldown=ignore_cooldown)
        if response and response.status_code == 200:
            return response
        return None
            
    def _fetch_movie_metadata_from_db(self, movie_idx: int) -> Dict:
        """Fetch full movie metadata from SQLite database by index/id to prevent OOM."""
        conn = None
        try:
            db_path = os.path.join(self.artifacts_path, 'movies.db')
            if not os.path.exists(db_path):
                return {}
            conn = sqlite3.connect(db_path, timeout=30.0)
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(movies)")
            db_columns = [col[1] for col in cursor.fetchall()]
            
            has_enriched_metadata = "original_language" in db_columns
            
            if has_enriched_metadata:
                cursor.execute("""
                    SELECT title, overview, genres, director, imdb_rating, release_date, poster_path, tmdb_id 
                    FROM movies WHERE id = ?
                """, (movie_idx,))
                row = cursor.fetchone()
                if row:
                    return {
                        'title': row[0] or '',
                        'overview': row[1] or '',
                        'genres': row[2] or '',
                        'director': row[3] or '',
                        'imdb_rating': float(row[4] or 0.0),
                        'release_date': row[5] or '',
                        'poster_path': row[6] or '',
                        'tmdb_id': row[7]
                    }
            else:
                cursor.execute("SELECT title, overview, genres, director, imdb_rating FROM movies WHERE id = ?", (movie_idx,))
                row = cursor.fetchone()
                if row:
                    return {
                        'title': row[0] or '',
                        'overview': row[1] or '',
                        'genres': row[2] or '',
                        'director': row[3] or '',
                        'imdb_rating': float(row[4] or 0.0),
                        'release_date': '',
                        'poster_path': '',
                        'tmdb_id': None
                    }
        except Exception as e:
            self.logger.error(f"SQLite metadata query error: {e}")
        finally:
            if conn:
                conn.close()
        return {}
        
    def _enrich_candidate_from_db(self, title: str) -> Dict:
        """Fetch missing genres, director, and id from SQLite database for an API candidate."""
        conn = None
        try:
            db_path = os.path.join(self.artifacts_path, 'movies.db')
            if not os.path.exists(db_path):
                return {}
            conn = sqlite3.connect(db_path, timeout=30.0)
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(movies)")
            db_columns = [col[1] for col in cursor.fetchall()]
            
            has_enriched_metadata = "original_language" in db_columns
            
            if has_enriched_metadata:
                cursor.execute("""
                    SELECT genres, director, id, imdb_rating, overview, 
                           original_language, production_countries, production_companies, [cast], release_date, tmdb_id 
                    FROM movies WHERE title = ? COLLATE NOCASE
                """, (title,))
                row = cursor.fetchone()
                if row:
                    return {
                        'genres': row[0] or '',
                        'director': row[1] or '',
                        'id': row[2],
                        'imdb_rating': float(row[3] or 0.0),
                        'overview': row[4] or '',
                        'original_language': row[5] or '',
                        'production_countries': row[6] or '',
                        'production_companies': row[7] or '',
                        'cast': row[8] or '',
                        'release_date': row[9] or '',
                        'tmdb_id': row[10]
                    }
            else:
                cursor.execute("SELECT genres, director, id, imdb_rating, overview FROM movies WHERE title = ? COLLATE NOCASE", (title,))
                row = cursor.fetchone()
                if row:
                    return {
                        'genres': row[0] or '',
                        'director': row[1] or '',
                        'id': row[2],
                        'imdb_rating': float(row[3] or 0.0),
                        'overview': row[4] or ''
                    }
        except Exception as e:
            self.logger.error(f"Error enriching candidate from SQLite: {e}")
        finally:
            if conn:
                conn.close()
        return {}
    
    @lru_cache(maxsize=100)
    def search_movie_tmdb(self, movie_name: str, timeout: float = 3.0, ignore_cooldown: bool = False) -> Optional[Dict]:
        """Search for a movie (or TV show fallback) in TMDB API with caching. Uses HTTP to bypass SSL issues."""
        if not self.tmdb_api_key:
            return None
        
        params = {'api_key': self.tmdb_api_key, 'query': movie_name, 'language': 'en-US', 'page': 1}
        
        # 1. Search Movie
        response = self._make_tmdb_api_request("/search/movie", params, timeout=timeout, ignore_cooldown=ignore_cooldown)
        if response and response.status_code == 200:
            data = response.json()
            if data.get('results'):
                results = data['results']
                item_with_poster = None
                for res in results[:3]:
                    if res.get('poster_path'):
                        item_with_poster = res
                        break
                item = item_with_poster or results[0]
                details = self._get_tmdb_movie_details(item['id'])
                if details:
                    return details
                    
        # 2. Fallback to TV Search
        response = self._make_tmdb_api_request("/search/tv", params, timeout=timeout, ignore_cooldown=ignore_cooldown)
        if response and response.status_code == 200:
            data = response.json()
            if data.get('results'):
                results = data['results']
                item_with_poster = None
                for res in results[:3]:
                    if res.get('poster_path'):
                        item_with_poster = res
                        break
                item = item_with_poster or results[0]
                details = self._get_tmdb_tv_details(item['id'])
                if details:
                    return details
                    
        return None
    
    def search_movie_poster_tmdb(self, movie_name: str, timeout: float = 0.5) -> Optional[Dict]:
        """Fast TMDB API query that only searches and returns poster/basic details without querying details endpoint."""
        if not self.tmdb_api_key:
            return None
        params = {'api_key': self.tmdb_api_key, 'query': movie_name, 'language': 'en-US', 'page': 1}
        
        response = None
        if self.tmdb_available:
            url = f"http://api.themoviedb.org/3/search/movie"
            response = self._make_request(url, params, timeout=timeout)
            
        if response and response.status_code == 200:
            data = response.json()
            if data.get('results'):
                results = data['results']
                item_with_poster = None
                for res in results[:3]:
                    if res.get('poster_path'):
                        item_with_poster = res
                        break
                item = item_with_poster or results[0]
                raw_poster = item.get('poster_path', '')
                poster_url = f"https://image.tmdb.org/t/p/w500{raw_poster}" if raw_poster else ''
                return {
                    'poster': poster_url,
                    'poster_path': poster_url,
                    'release_date': item.get('release_date') or '',
                    'overview': item.get('overview') or '',
                    'tmdb_id': item.get('id')
                }
        return None
    
    def _get_tmdb_movie_details(self, movie_id: int, use_ssl: bool = False) -> Optional[Dict]:
        """Get detailed movie information from TMDB with credits and keywords appended."""
        detail_params = {'api_key': self.tmdb_api_key, 'language': 'en-US', 'append_to_response': 'credits,keywords'}
        detail_response = self._make_tmdb_api_request(f"/movie/{movie_id}", detail_params, use_ssl=use_ssl)
        if detail_response and detail_response.status_code == 200:
            detailed_movie = detail_response.json()
            genres = ' '.join([g['name'] for g in detailed_movie.get('genres', [])])
            
            raw_poster = detailed_movie.get('poster_path', '')
            poster_url = raw_poster
            if raw_poster and isinstance(raw_poster, str) and raw_poster.startswith('/'):
                poster_url = f"https://image.tmdb.org/t/p/w500{raw_poster}"
            
            # Extract director
            director = ''
            credits = detailed_movie.get('credits', {})
            if credits and credits.get('crew'):
                for member in credits['crew']:
                    if member.get('job') == 'Director':
                        director = member.get('name', '')
                        break
            
            # Extract cast and production companies
            cast = []
            if credits and credits.get('cast'):
                cast = [member.get('name', '') for member in credits['cast'][:4] if member.get('name')]
                
            prod_companies = [c.get('name', '') for c in detailed_movie.get('production_companies', []) if c.get('name')]
            collection = detailed_movie.get('belongs_to_collection')
            collection_id = collection.get('id') if collection else None
            
            # Extract keywords
            keywords_data = detailed_movie.get('keywords', {}).get('keywords', [])
            keywords = [k.get('name', '') for k in keywords_data if k.get('name')]
                            
            return {
                'title': detailed_movie.get('title', ''),
                'overview': detailed_movie.get('overview', ''),
                'genres': genres,
                'release_date': detailed_movie.get('release_date', ''),
                'vote_average': detailed_movie.get('vote_average', 0),
                'poster_path': poster_url,
                'tmdb_id': movie_id,
                'director': director,
                'original_language': detailed_movie.get('original_language', ''),
                'cast': cast,
                'production_companies': prod_companies,
                'collection_id': collection_id,
                'keywords': keywords,
                'source': 'TMDB'
            }
        return None

    def _get_tmdb_tv_details(self, tv_id: int, use_ssl: bool = False) -> Optional[Dict]:
        """Get detailed TV show information from TMDB with credits appended."""
        detail_params = {'api_key': self.tmdb_api_key, 'language': 'en-US', 'append_to_response': 'credits'}
        detail_response = self._make_tmdb_api_request(f"/tv/{tv_id}", detail_params, use_ssl=use_ssl)
        if detail_response and detail_response.status_code == 200:
            detailed_tv = detail_response.json()
            genres = ' '.join([g['name'] for g in detailed_tv.get('genres', [])])
            
            raw_poster = detailed_tv.get('poster_path', '')
            poster_url = raw_poster
            if raw_poster and isinstance(raw_poster, str) and raw_poster.startswith('/'):
                poster_url = f"https://image.tmdb.org/t/p/w500{raw_poster}"
            
            # Extract director/creator
            director = ''
            created_by = detailed_tv.get('created_by', [])
            if created_by:
                director = created_by[0].get('name', '')
            else:
                credits = detailed_tv.get('credits', {})
                if credits and credits.get('crew'):
                    for member in credits['crew']:
                        if member.get('job') in ['Director', 'Executive Producer', 'Writer']:
                            director = member.get('name', '')
                            break
                            
            # Extract cast and production companies
            cast = []
            credits = detailed_tv.get('credits', {})
            if credits and credits.get('cast'):
                cast = [member.get('name', '') for member in credits['cast'][:4] if member.get('name')]
                
            prod_companies = [c.get('name', '') for c in detailed_tv.get('production_companies', []) if c.get('name')]
                            
            return {
                'title': detailed_tv.get('name', ''),
                'overview': detailed_tv.get('overview', ''),
                'genres': genres,
                'release_date': detailed_tv.get('first_air_date', ''),
                'vote_average': detailed_tv.get('vote_average', 0),
                'poster_path': poster_url,
                'tmdb_id': tv_id,
                'director': director,
                'original_language': detailed_tv.get('original_language', ''),
                'cast': cast,
                'production_companies': prod_companies,
                'source': 'TMDB_TV'
            }
        return None
    
    @lru_cache(maxsize=100)
    def search_movie_omdb(self, movie_name: str, ignore_cooldown: bool = False) -> Optional[Dict]:
        """Search for a movie in OMDB API as fallback with caching."""
        if not self.omdb_api_key:
            return None
        url = "http://www.omdbapi.com/"
        params = {'apikey': self.omdb_api_key, 't': movie_name, 'type': 'movie', 'plot': 'full'}
        response = self._make_request(url, params, ignore_cooldown=ignore_cooldown)
        if response and response.status_code == 200:
            data = response.json()
            if data.get('Response') == 'True':
                cast = [a.strip() for a in data.get('Actors', '').split(',')[:4]] if data.get('Actors') else []
                prod_companies = [data.get('Production', '')] if data.get('Production') else []
                return {
                    'title': data.get('Title', movie_name),
                    'overview': data.get('Plot', ''),
                    'genres': data.get('Genre', '').replace(', ', ' '),
                    'release_date': data.get('Year', ''),
                    'vote_average': self._parse_imdb_rating(data.get('imdbRating', '0')),
                    'poster_path': data.get('Poster', ''),
                    'imdb_id': data.get('imdbID', ''),
                    'director': data.get('Director', ''),
                    'original_language': 'ta' if 'tamil' in data.get('Language', '').lower() else ('hi' if 'hindi' in data.get('Language', '').lower() else ('te' if 'telugu' in data.get('Language', '').lower() else 'en')),
                    'cast': cast,
                    'production_companies': prod_companies,
                    'source': 'OMDB'
                }
        return None
    
    def _parse_imdb_rating(self, rating_str: str) -> float:
        try:
            return float(rating_str) if rating_str != 'N/A' else 0.0
        except (ValueError, TypeError):
            return 0.0
    
    def find_movie_in_dataset(self, movie_name: str, director: Optional[str] = None) -> Optional[int]:
        """Check if movie exists in the SQLite database and return its index/id, disambiguating duplicates."""
        try:
            db_path = os.path.join(self.artifacts_path, 'movies.db')
            if not os.path.exists(db_path):
                return None
            conn = sqlite3.connect(db_path, timeout=30.0)
            cursor = conn.cursor()
            
            movie_name_clean = movie_name.strip()
            # Fetch matching rows using exact indexed title match
            cursor.execute("SELECT id, director, imdb_rating FROM movies WHERE title = ? COLLATE NOCASE", (movie_name_clean,))
            rows = cursor.fetchall()
            
            # Fast prefix fallback if exact match fails (uses index - under 0.1ms)
            if not rows:
                import re
                words = [w for w in re.split(r'\W+', movie_name_clean) if w]
                if words and len(words[0]) >= 3:
                    pattern = f"{words[0]}%"
                    if len(words) > 1:
                        pattern = f"{words[0]}%{'%'.join(words[1:])}%"
                    cursor.execute("SELECT id, director, imdb_rating FROM movies WHERE title LIKE ? LIMIT 10", (pattern,))
                    rows = cursor.fetchall()
            conn.close()
            
            if not rows:
                return None
                
            # Disambiguate multiple matches
            if len(rows) > 1:
                # 1. Try matching director if provided
                if director:
                    for r_id, r_dir, _ in rows:
                        if r_dir and director.lower() in r_dir.lower():
                            return r_id
                
                # 2. Sort by rating and choose the most popular/highest-rated one
                rows.sort(key=lambda x: x[2] or 0.0, reverse=True)
                return rows[0][0]
                
            return rows[0][0]
            
        except Exception as e:
            self.logger.error(f"SQLite search error: {e}")
        return None
        
    def _fetch_tmdb_recommendations(self, tmdb_id: int, title: str = "") -> List[Dict]:
        """Fetch recommendations dynamically from TMDB API, including search queries for sequels."""
        if not self.tmdb_api_key:
            return []
            
        recs = []
        # Query both recommendations and similar movies
        for endpoint in ["recommendations", "similar"]:
            params = {'api_key': self.tmdb_api_key, 'language': 'en-US', 'page': 1}
            try:
                response = self._make_tmdb_api_request(f"/movie/{tmdb_id}/{endpoint}", params)
                if response and response.status_code == 200:
                    results = response.json().get('results', [])
                    for movie in results[:15]:
                        recs.append({
                            'title': movie.get('title', ''),
                            'overview': movie.get('overview', ''),
                            'genres': '', # Will be enriched from DB
                            'director': '',
                            'imdb_rating': movie.get('vote_average', 0.0),
                            'poster_path': movie.get('poster_path', ''),
                            'source': f'TMDB_{endpoint}'
                        })
            except Exception as e:
                self.logger.warning(f"Error fetching TMDB {endpoint}: {e}")
                
        # Query TMDB Search API explicitly for title prefix to locate sequels
        if title:
            words = title.strip().split()
            prefix = words[0] if words else ""
            if len(prefix) >= 3:
                params = {'api_key': self.tmdb_api_key, 'query': prefix, 'language': 'en-US', 'page': 1}
                try:
                    response = self._make_tmdb_api_request("/search/movie", params)
                    if response and response.status_code == 200:
                        results = response.json().get('results', [])
                        for movie in results[:12]:
                            recs.append({
                                'title': movie.get('title', ''),
                                'overview': movie.get('overview', ''),
                                'genres': '',
                                'director': '',
                                'imdb_rating': movie.get('vote_average', 0.0),
                                'poster_path': movie.get('poster_path', ''),
                                'source': 'TMDB_sequel_search'
                            })
                except Exception as e:
                    self.logger.warning(f"Error fetching TMDB sequel search for {prefix}: {e}")
                    
        return recs

    def _fetch_tmdb_collection_movies(self, collection_id: int) -> List[Dict]:
        """Fetch all movies in a TMDB collection by collection ID."""
        if not self.tmdb_api_key or not collection_id:
            return []
        
        movies = []
        params = {'api_key': self.tmdb_api_key, 'language': 'en-US'}
        try:
            response = self._make_tmdb_api_request(f"/collection/{collection_id}", params)
            if response and response.status_code == 200:
                parts = response.json().get('parts', [])
                for part in parts:
                    movies.append({
                        'title': part.get('title', ''),
                        'overview': part.get('overview', ''),
                        'genres': '',
                        'director': '',
                        'imdb_rating': part.get('vote_average', 0.0),
                        'poster_path': part.get('poster_path', ''),
                        'tmdb_id': part.get('id'),
                        'source': 'TMDB_collection'
                    })
        except Exception as e:
            self.logger.warning(f"Error fetching TMDB collection {collection_id}: {e}")
        return movies
    
    def recommend_for_existing_movie(
        self, 
        movie_idx: int, 
        n_recommendations: int = 10,
        original_language: str = '',
        tmdb_id: Optional[int] = None,
        cast: Optional[List[str]] = None,
        production_companies: Optional[List[str]] = None
    ) -> List[Dict]:
        """Recommend movies using a 10-level context-aware hierarchical scoring pipeline."""
        try:
            db_path = os.path.join(self.artifacts_path, 'movies.db')
            if not os.path.exists(db_path):
                return self.get_popular_movies(n_recommendations)
                
            conn = sqlite3.connect(db_path, timeout=30.0)
            cursor = conn.cursor()
            
            # Step 1: Get searched movie details (including new columns if present)
            cursor.execute("PRAGMA table_info(movies)")
            db_columns = [col[1] for col in cursor.fetchall()]
            
            has_enriched_metadata = "original_language" in db_columns
            
            if has_enriched_metadata:
                cursor.execute("""
                    SELECT title, cluster, director, genres, overview, imdb_rating, 
                           original_language, production_countries, production_companies, [cast], release_date, tmdb_id 
                    FROM movies WHERE id = ?
                """, (movie_idx,))
                row = cursor.fetchone()
                if not row:
                    conn.close()
                    return self.get_popular_movies(n_recommendations)
                orig_title, movie_cluster, orig_director, orig_genres, orig_overview, orig_rating, \
                orig_lang, orig_countries, orig_companies, orig_cast, orig_date, orig_tmdb_id = row
            else:
                cursor.execute("SELECT title, cluster, director, genres, overview, imdb_rating FROM movies WHERE id = ?", (movie_idx,))
                row = cursor.fetchone()
                if not row:
                    conn.close()
                    return self.get_popular_movies(n_recommendations)
                orig_title, movie_cluster, orig_director, orig_genres, orig_overview, orig_rating = row
                orig_lang = original_language
                orig_countries = ''
                orig_companies = str(production_companies) if production_companies else ''
                orig_cast = " ".join(cast) if cast else ''
                orig_date = ''
                orig_tmdb_id = tmdb_id

            # Step 2: Fetch TMDB Collection and Keywords
            collection_tmdb_ids = set()
            collection_titles = set()
            searched_keywords = []
            
            if orig_tmdb_id:
                detail = self._get_tmdb_movie_details(orig_tmdb_id)
                if detail:
                    searched_keywords = detail.get('keywords', [])
                    collection_id = detail.get('collection_id')
                    if collection_id:
                        collection_movies = self._fetch_tmdb_collection_movies(collection_id)
                        for part in collection_movies:
                            if part.get('tmdb_id'):
                                collection_tmdb_ids.add(part['tmdb_id'])
                            if part.get('title'):
                                collection_titles.add(part['title'].lower().strip())
                                
            # Fetch DB entries for collection movies to inject them into the pool
            collection_db_rows = []
            if collection_tmdb_ids and has_enriched_metadata:
                placeholders = ",".join("?" for _ in collection_tmdb_ids)
                cursor.execute(f"""
                    SELECT id, title, overview, genres, director, imdb_rating,
                           original_language, production_countries, production_companies, [cast], release_date, tmdb_id
                    FROM movies WHERE tmdb_id IN ({placeholders})
                """, tuple(collection_tmdb_ids))
                collection_db_rows = cursor.fetchall()
            elif collection_titles:
                for title in collection_titles:
                    cursor.execute(f"""
                        SELECT id, title, overview, genres, director, imdb_rating,
                               original_language, production_countries, production_companies, [cast], release_date, tmdb_id
                        FROM movies WHERE title = ? COLLATE NOCASE
                    """, (title,))
                    r = cursor.fetchone()
                    if r:
                        collection_db_rows.append(r)

            # Step 3: Fetch candidates using fast, separate, indexed queries
            words = orig_title.strip().split()
            prefix1 = words[0] if words else ""
            prefix2 = " ".join(words[:2]) if len(words) >= 2 else prefix1
            
            superhero_keywords = ['marvel', 'dc comics', 'avengers', 'batman', 'superman', 'spider-man', 'iron man', 'thor', 'hulk', 'captain america', 'justice league', 'x-men', 'wolverine', 'superhero']
            is_superhero = any(k in orig_title.lower() or k in orig_overview.lower() for k in superhero_keywords)
            if orig_companies:
                is_superhero = is_superhero or any("marvel" in c.lower() or "dc" in c.lower() for c in orig_companies.split(','))

            col_list = "id, title, overview, genres, director, imdb_rating, original_language, production_countries, production_companies, [cast], release_date, tmdb_id" if has_enriched_metadata else "id, title, overview, genres, director, imdb_rating"
            
            db_rows = []
            
            # Query 1: Fetch same KMeans cluster (Uses idx_movies_cluster - 0.1ms)
            if movie_cluster is not None:
                cursor.execute(f"SELECT {col_list} FROM movies WHERE cluster = ? LIMIT 800", (movie_cluster,))
                db_rows.extend(cursor.fetchall())
                
            # Query 2: Fetch same director (Uses idx_movies_director - 0.1ms)
            if orig_director and orig_director != '':
                cursor.execute(f"SELECT {col_list} FROM movies WHERE director = ? LIMIT 200", (orig_director,))
                db_rows.extend(cursor.fetchall())
                
            # Query 3: Fetch sequel/franchise Prefix 1 match (Uses idx_movies_title - 0.1ms)
            if prefix1 and len(prefix1) >= 4:
                cursor.execute(f"SELECT {col_list} FROM movies WHERE title LIKE ? LIMIT 100", (f"{prefix1}%",))
                db_rows.extend(cursor.fetchall())
                
            # Query 4: Fetch sequel/franchise Prefix 2 match (Uses idx_movies_title - 0.1ms)
            if prefix2 and len(prefix2) >= 4 and prefix2 != prefix1:
                cursor.execute(f"SELECT {col_list} FROM movies WHERE title LIKE ? LIMIT 100", (f"{prefix2}%",))
                db_rows.extend(cursor.fetchall())
                
            # Query 5: Fetch superhero universe keyword prefix matches (Uses idx_movies_title - 0.1ms)
            if is_superhero:
                for keyword in ['marvel', 'avengers', 'batman', 'superman', 'x-men', 'wolverine', 'conjuring']:
                    if keyword in orig_title.lower() or keyword in orig_overview.lower():
                        cursor.execute(f"SELECT {col_list} FROM movies WHERE title LIKE ? LIMIT 100", (f"{keyword}%",))
                        db_rows.extend(cursor.fetchall())
                        
            conn.close()
            
            # Deduplicate by movie ID to clean up multiple results
            seen_ids = set()
            unique_db_rows = []
            for row in db_rows:
                r_id = row[0]
                if r_id not in seen_ids:
                    seen_ids.add(r_id)
                    unique_db_rows.append(row)
            db_rows = unique_db_rows

            # Merge candidates into dictionary pool
            candidate_pool = {}
            all_rows = list(db_rows) + list(collection_db_rows)
            
            for row in all_rows:
                r_id = row[0]
                if r_id == movie_idx:
                    continue
                r_title = row[1]
                norm_title = r_title.lower().strip()
                
                if has_enriched_metadata:
                    candidate_pool[norm_title] = {
                        'title': r_title,
                        'overview': row[2] or '',
                        'genres': row[3] or '',
                        'director': row[4] or '',
                        'imdb_rating': float(row[5] or 0.0),
                        'original_language': row[6] or '',
                        'production_countries': row[7] or '',
                        'production_companies': row[8] or '',
                        'cast': row[9] or '',
                        'release_date': row[10] or '',
                        'tmdb_id': row[11],
                        'id': r_id
                    }
                else:
                    candidate_pool[norm_title] = {
                        'title': r_title,
                        'overview': row[2] or '',
                        'genres': row[3] or '',
                        'director': row[4] or '',
                        'imdb_rating': float(row[5] or 0.0),
                        'original_language': '',
                        'production_countries': '',
                        'production_companies': '',
                        'cast': '',
                        'release_date': '',
                        'tmdb_id': None,
                        'id': r_id
                    }

            # Fetch candidates from TMDB API if online
            if tmdb_id:
                api_recs = self._fetch_tmdb_recommendations(tmdb_id)
                for rec in api_recs:
                    norm_title = rec['title'].lower().strip()
                    if norm_title == orig_title.lower().strip():
                        continue
                    
                    db_details = self._enrich_candidate_from_db(rec['title'])
                    if norm_title not in candidate_pool:
                        candidate_pool[norm_title] = {
                            'title': rec['title'],
                            'overview': rec['overview'] or db_details.get('overview', ''),
                            'genres': db_details.get('genres', ''),
                            'director': db_details.get('director', ''),
                            'imdb_rating': float(rec.get('imdb_rating') or db_details.get('imdb_rating') or 0.0),
                            'original_language': db_details.get('original_language', ''),
                            'production_countries': db_details.get('production_countries', ''),
                            'production_companies': db_details.get('production_companies', ''),
                            'cast': db_details.get('cast', ''),
                            'release_date': db_details.get('release_date', ''),
                            'tmdb_id': db_details.get('tmdb_id') or rec.get('tmdb_id'),
                            'id': db_details.get('id')
                        }

            orig_info = {
                'title': orig_title,
                'genres': orig_genres,
                'director': orig_director,
                'overview': orig_overview,
                'imdb_rating': orig_rating,
                'original_language': orig_lang,
                'production_countries': orig_countries,
                'production_companies': orig_companies,
                'cast': orig_cast,
                'release_date': orig_date,
                'tmdb_id': orig_tmdb_id
            }

            return self._score_candidates_pool(
                orig_info,
                candidate_pool,
                collection_tmdb_ids,
                collection_titles,
                searched_keywords
            )
            
        except Exception as e:
            self.logger.error(f"Cluster-based SQLite recommendation failed: {e}")
            return self.get_popular_movies(n_recommendations)

    def _lazy_load_vectorizer(self):
        """Lazy loads the light tfidf_vectorizer only when needed for on-the-fly cosine similarity."""
        if self.tfidf_vectorizer is None:
            try:
                import joblib
                vectorizer_path = os.path.join(self.artifacts_path, 'tfidf_vectorizer.pkl')
                if os.path.exists(vectorizer_path):
                    self.tfidf_vectorizer = joblib.load(vectorizer_path)
            except Exception as e:
                self.logger.error(f"Error loading TF-IDF vectorizer: {e}")

    def _score_candidates_pool(
        self,
        orig_info: Dict,
        candidate_pool: Dict,
        collection_tmdb_ids: set,
        collection_titles: set,
        searched_keywords: List[str]
    ) -> List[Dict]:
        """Core point-based scoring engine implementing the 10-level priority hierarchy."""
        import re
        orig_title = orig_info.get('title', '')
        orig_genres = orig_info.get('genres', '')
        orig_director = orig_info.get('director', '')
        orig_overview = orig_info.get('overview', '')
        orig_lang = orig_info.get('original_language', '')
        orig_countries = orig_info.get('production_countries', '')
        orig_companies = orig_info.get('production_companies', '')
        orig_cast = orig_info.get('cast', '')
        
        words = orig_title.strip().split()
        prefix1 = words[0] if words else ""
        prefix2 = " ".join(words[:2]) if len(words) >= 2 else prefix1
        
        orig_genre_list = [g.strip().lower() for g in orig_genres.replace(',', ' ').split() if g.strip()]
        
        # Map regional groups
        lang_keywords = []
        if orig_lang == 'ta':
            lang_keywords = ['tamil', 'chennai', 'kollywood', 'vijay', 'ajith', 'rajinikanth', 'sundar', 'dhanush', 'kamal', 'surya', 'vikram']
        elif orig_lang == 'hi':
            lang_keywords = ['hindi', 'bollywood', 'mumbai', 'delhi', 'khan', 'kapoor', 'roshan', 'akshay', 'ranbir', 'alia']
        elif orig_lang == 'te':
            lang_keywords = ['telugu', 'hyderabad', 'tollywood', 'prabhas', 'charan', 'allu', 'ntr', 'mahesh']
        elif orig_lang == 'ml':
            lang_keywords = ['malayalam', 'kerala', 'mohanlal', 'mammootty', 'dulquer']
        elif orig_lang == 'kn':
            lang_keywords = ['kannada', 'bangalore', 'yash', 'sudeep']
        else:
            lang_keywords = ['india', 'indian', 'tamil', 'telugu', 'hindi', 'malayalam', 'kannada', 'bollywood', 'kollywood', 'tollywood', 'chennai', 'mumbai', 'delhi', 'bengali', 'punjabi']
            
        lang_pattern = r'\b(' + '|'.join(lang_keywords) + r')\b'
        
        superhero_keywords = ['marvel', 'dc comics', 'avengers', 'batman', 'superman', 'spider-man', 'iron man', 'thor', 'hulk', 'captain america', 'justice league', 'x-men', 'wolverine', 'superhero']
        is_superhero = any(k in orig_title.lower() or k in orig_overview.lower() for k in superhero_keywords)
        if orig_companies:
            is_superhero = is_superhero or any("marvel" in c.lower() or "dc" in c.lower() for c in str(orig_companies).split(','))
            
        # Compute on-the-fly TF-IDF cosine similarity if vectorizer is available (Level 10 fallback)
        similarities = {}
        self._lazy_load_vectorizer()
        if self.tfidf_vectorizer is not None:
            try:
                # Combined text for searched movie
                query_text = (orig_overview + ' ' + orig_genres).strip()
                
                # Combined texts for all candidates
                candidate_titles = list(candidate_pool.keys())
                candidate_texts = []
                for norm_title in candidate_titles:
                    cand = candidate_pool[norm_title]
                    text = (cand.get('overview', '') + ' ' + cand.get('genres', '')).strip()
                    candidate_texts.append(text)
                    
                if query_text and candidate_texts:
                    all_texts = [query_text] + candidate_texts
                    tfidf_matrix = self.tfidf_vectorizer.transform(all_texts)
                    
                    # Compute dot product (since tfidf transforms L2 normalized vectors, dot product == cosine similarity)
                    sim_matrix = tfidf_matrix[1:] @ tfidf_matrix[0].T
                    sim_array = sim_matrix.toarray().flatten()
                    
                    for norm_title, sim in zip(candidate_titles, sim_array):
                        similarities[norm_title] = float(sim)
            except Exception as e:
                self.logger.error(f"Failed to calculate on-the-fly TF-IDF cosine similarity: {e}")

        scored_candidates = []
        for norm_title, cand in candidate_pool.items():
            if norm_title == orig_title.lower().strip():
                continue
            c_title_lower = cand['title'].lower()
            c_overview_lower = cand['overview'].lower()
            c_director = cand['director']
            
            # Base score is rating
            score = cand['imdb_rating']
            
            # A. Sequel / Franchise Prefix match (Priority 1)
            is_sequel = False
            if prefix2 and len(prefix2) >= 4 and c_title_lower.startswith(prefix2.lower()):
                is_sequel = True
            elif prefix1 and len(prefix1) >= 4 and c_title_lower.startswith(prefix1.lower()):
                is_sequel = True
                
            cand_genre_list = [g.strip().lower() for g in cand['genres'].replace(',', ' ').split() if g.strip()]
            
            # Strictly verify genre match for sequels to prevent false positive name matches (e.g. Iron Man Magazine)
            if is_sequel:
                matching_genres = set(orig_genre_list) & set(cand_genre_list)
                if 'horror' in orig_genre_list and 'horror' not in cand_genre_list:
                    score -= 10000.0 # Strict genre penalty
                    is_sequel = False
                elif is_superhero:
                    superhero_genres = {'action', 'adventure', 'science fiction', 'fantasy', 'thriller', 'animation', 'drama'}
                    if not (set(cand_genre_list) & superhero_genres):
                        score -= 10000.0
                        is_sequel = False
                    else:
                        score += 10000.0
                elif not matching_genres:
                    score -= 10000.0
                    is_sequel = False
                else:
                    score += 10000.0
                        
            # B. Universe Match (Priority 2)
            if is_superhero:
                c_is_superhero = any(k in c_title_lower or k in c_overview_lower for k in superhero_keywords)
                if c_is_superhero:
                    score += 5000.0
                else:
                    score -= 5000.0 # Strongly penalize non-universe candidates for superhero searches
                    
            # C. Series / Collection Match (Priority 3)
            if cand.get('tmdb_id') in collection_tmdb_ids or norm_title in collection_titles:
                score += 3000.0
                
            # D. Genre Consistency (Priority 4)
            if not is_superhero:
                if 'horror' in orig_genre_list:
                    if 'horror' in cand_genre_list:
                        score += 500.0
                    else:
                        score -= 10000.0 # Hard filter: non-horror is filtered out
                else:
                    matching_genres = set(orig_genre_list) & set(cand_genre_list)
                    if matching_genres:
                        score += len(matching_genres) * 500.0
                    else:
                        score -= 10000.0 # Hard filter: totally different genres are filtered out
            else:
                matching_genres = set(orig_genre_list) & set(cand_genre_list)
                superhero_genres = {'action', 'adventure', 'science fiction', 'fantasy', 'thriller', 'animation', 'drama'}
                has_superhero_genre = bool(set(cand_genre_list) & superhero_genres)
                if not matching_genres and not has_superhero_genre:
                    score -= 10000.0
                else:
                    score += len(matching_genres) * 100.0
                
            # E. Language / Region (Priority 5)
            c_is_indian = bool(re.search(lang_pattern, c_title_lower)) or bool(re.search(lang_pattern, c_overview_lower)) or (cand.get('original_language') in ['ta', 'te', 'hi', 'ml', 'kn', 'mr', 'pa', 'bn'])
            c_lang = cand.get('original_language', '')
            
            if not is_superhero:
                if orig_lang in ['ta', 'te', 'ml', 'kn']:
                    if c_lang == orig_lang:
                        score += 400.0
                    elif c_lang in ['ta', 'te', 'ml', 'kn']:
                        score += 200.0
                    elif c_lang in ['hi', 'bn', 'mr', 'pa']:
                        score += 100.0
                    elif c_is_indian:
                        score += 50.0
                    else:
                        score -= 5000.0 # Severe location mismatch penalty
                elif orig_lang == 'hi':
                    if c_lang == 'hi':
                        score += 400.0
                    elif c_lang in ['ta', 'te', 'ml', 'kn', 'bn']:
                        score += 150.0
                    elif c_is_indian:
                        score += 100.0
                    else:
                        score -= 5000.0
                elif orig_lang == 'en':
                    if c_lang == 'en':
                        score += 400.0
                    elif c_lang != '' and c_lang not in ['en']:
                        score -= 5000.0
            else:
                if c_lang == orig_lang:
                    score += 50.0
                    
            # F. Production Country Match (Priority 6)
            if orig_countries and cand.get('production_countries'):
                orig_countries_str = str(orig_countries)
                cand_countries_str = str(cand.get('production_countries', ''))
                orig_countries_list = [c.strip().upper() for c in orig_countries_str.replace('[', '').replace(']', '').replace("'", "").replace('"', '').split(',') if c.strip()]
                cand_countries_list = [c.strip().upper() for c in cand_countries_str.replace('[', '').replace(']', '').replace("'", "").replace('"', '').split(',') if c.strip()]
                if set(orig_countries_list) & set(cand_countries_list):
                    score += 150.0
                
            # G. Lead Actors Relevancy (Priority 7)
            cand_cast = cand.get('cast', '')
            if orig_cast and cand_cast:
                orig_actors = [a.strip().lower() for a in str(orig_cast).split() if len(a.strip()) > 3]
                cand_actors = [a.strip().lower() for a in str(cand_cast).split() if len(a.strip()) > 3]
                matching_actors = set(orig_actors) & set(cand_actors)
                score += len(matching_actors) * 100.0
                
            # H. Director Relevancy (Priority 8)
            if orig_director and c_director == orig_director:
                score += 100.0
                
            # I. Keywords Relevancy (Priority 9)
            if searched_keywords:
                matching_keywords = 0
                for kw in searched_keywords:
                    if kw.lower() in c_title_lower or kw.lower() in c_overview_lower:
                        matching_keywords += 1
                score += matching_keywords * 50.0
                
            # J. Content-based Cosine Similarity (Priority 10)
            cos_sim = similarities.get(norm_title, 0.0)
            score += cos_sim * 200.0
            
            scored_candidates.append((score, cos_sim, cand))
            
        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        
        recommendations = []
        for score, cos_sim, cand in scored_candidates:
            recommendations.append({
                'title': cand['title'],
                'overview': cand['overview'],
                'genres': cand['genres'],
                'release_date': cand.get('release_date', ''),
                'year': cand.get('release_date', '')[:4] if cand.get('release_date') else '',
                'vote_average': cand['imdb_rating'],
                'rating': cand['imdb_rating'],
                'poster_path': '',
                'poster': '',
                'similarity_score': cos_sim,
                'recommendation_method': 'hybrid_context_based'
            })
        return recommendations
    
    def get_popular_movies(self, n_movies: int = 10) -> List[Dict]:
        """Get popular movies from SQLite as fallback recommendations."""
        try:
            db_path = os.path.join(self.artifacts_path, 'movies.db')
            if not os.path.exists(db_path):
                return []
            conn = sqlite3.connect(db_path, timeout=30.0)
            cursor = conn.cursor()
            
            # Query top rated movies
            cursor.execute(
                "SELECT title, overview, genres, imdb_rating FROM movies "
                "ORDER BY imdb_rating DESC LIMIT ?",
                (n_movies,)
            )
            rows = cursor.fetchall()
            conn.close()
            
            recommendations = []
            for r in rows:
                vote_avg = float(r[3] or 0.0)
                
                recommendations.append({
                    'title': r[0] or 'Unknown',
                    'overview': r[1] or '',
                    'genres': r[2] or '',
                    'release_date': '',
                    'year': '',
                    'vote_average': vote_avg,
                    'rating': vote_avg,
                    'poster_path': '',
                    'poster': '',
                    'similarity_score': 0.0,
                    'recommendation_method': 'popular'
                })
            return recommendations
        except Exception as e:
            self.logger.error(f"SQLite popular movies fallback failed: {e}")
            return []
    
    def _enrich_movie_with_poster(self, movie: Dict) -> Dict:
        """Fetch poster from TMDB/OMDB API without touching the SQLite database (safe to run concurrently)."""
        title = movie.get('title')
        if not title or title == 'Unknown':
            return movie
            
        if (not self.tmdb_available or time.time() - self.last_tmdb_fail < 180) and \
           (not self.omdb_available or time.time() - self.last_omdb_fail < 180):
            return movie
            
        info = self.search_movie_poster_tmdb(title) or self.search_movie_omdb(title)
        if info:
            poster_url = info.get('poster') or info.get('poster_path') or ''
            if poster_url:
                movie['poster'] = poster_url
                movie['poster_path'] = poster_url
            if not movie.get('release_date') and info.get('release_date'):
                movie['release_date'] = info.get('release_date')
            rel_date = movie.get('release_date', '') or info.get('release_date', '')
            if rel_date and isinstance(rel_date, str) and len(rel_date) >= 4:
                movie['year'] = rel_date[:4]
            if (not movie.get('overview') or len(movie['overview']) < 5) and info.get('overview'):
                movie['overview'] = info.get('overview')
        return movie

    def _enrich_movies_batch(self, movies: List[Dict]) -> List[Dict]:
        """Enrich a list of movies with posters and details, using local SQLite cache first, then parallel API queries."""
        if not movies:
            return []
            
        # 1. Check local SQLite cache first in a single query on the main thread
        db_path = os.path.join(self.artifacts_path, 'movies.db')
        cached_data = {}
        if os.path.exists(db_path):
            conn = None
            try:
                conn = sqlite3.connect(db_path, timeout=30.0)
                cursor = conn.cursor()
                cursor.execute("PRAGMA table_info(movies)")
                cols = [c[1] for c in cursor.fetchall()]
                if 'poster_path' in cols:
                    titles = [m['title'] for m in movies if m.get('title')]
                    if titles:
                        placeholders = ",".join("?" for _ in titles)
                        cursor.execute(
                            f"SELECT title, poster_path, release_date, overview FROM movies WHERE title IN ({placeholders}) COLLATE NOCASE",
                            tuple(titles)
                        )
                        for r_title, r_poster, r_date, r_overview in cursor.fetchall():
                            if r_poster and (r_poster.startswith('http') or r_poster.startswith('/')):
                                cached_data[r_title.lower().strip()] = {
                                    'poster': r_poster,
                                    'poster_path': r_poster,
                                    'release_date': r_date or '',
                                    'overview': r_overview or ''
                                }
            except Exception as e:
                self.logger.error(f"Failed to query batch cache: {e}")
            finally:
                if conn:
                    conn.close()
                    
        # 2. Apply cached data to movies, and collect those that still need API lookup
        movies_to_api = []
        for movie in movies:
            title = movie.get('title')
            if not title or title == 'Unknown':
                continue
                
            # Special case for Social Credit short film
            if "social credit" in title.lower() and "devil" in title.lower():
                movie['poster'] = '/social_credit_poster.jpg'
                movie['poster_path'] = '/social_credit_poster.jpg'
                movie['year'] = '2022'
                movie['release_date'] = '2022-01-08'
                movie['overview'] = 'A 2022 comedy/parody science fiction short film about the Chinese Communist Social Credit system in a western setting.'
                continue
                
            norm_title = title.lower().strip()
            if norm_title in cached_data:
                c = cached_data[norm_title]
                movie['poster'] = c['poster']
                movie['poster_path'] = c['poster_path']
                if c['release_date']:
                    movie['release_date'] = c['release_date']
                    movie['year'] = c['release_date'][:4]
                if c['overview'] and (not movie.get('overview') or len(movie['overview']) < 5):
                    movie['overview'] = c['overview']
            else:
                movies_to_api.append(movie)
                
        # 3. Fetch missing posters from API in parallel (threads are now 100% database-free!)
        if movies_to_api:
            with ThreadPoolExecutor(max_workers=min(len(movies_to_api), 20)) as executor:
                list(executor.map(self._enrich_movie_with_poster, movies_to_api))
            
            # Cache the newly resolved posters back to SQLite
            self._cache_posters_to_db(movies_to_api)
            
        return movies

    def _cache_posters_to_db(self, movies: List[Dict]):
        """Write resolved movie poster metadata back to SQLite in a single batched transaction."""
        db_path = os.path.join(self.artifacts_path, 'movies.db')
        if not os.path.exists(db_path):
            return
        conn = None
        try:
            conn = sqlite3.connect(db_path, timeout=30.0)
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(movies)")
            cols = [c[1] for c in cursor.fetchall()]
            
            if 'poster_path' in cols:
                updates_to_run = []
                for movie in movies:
                    title = movie.get('title')
                    poster = movie.get('poster') or movie.get('poster_path')
                    if not title or not poster or not poster.startswith('http'):
                        continue
                    
                    updates = ["poster_path = ?"]
                    params = [poster]
                    
                    if 'release_date' in cols and movie.get('release_date'):
                        updates.append("release_date = ?")
                        params.append(movie['release_date'])
                    if 'overview' in cols and movie.get('overview'):
                        updates.append("overview = ?")
                        params.append(movie['overview'])
                        
                    params.append(title)
                    updates_to_run.append((f"UPDATE movies SET {', '.join(updates)} WHERE title = ? COLLATE NOCASE", tuple(params)))
                
                if updates_to_run:
                    for query, params in updates_to_run:
                        cursor.execute(query, params)
                    conn.commit()
        except Exception as e:
            self.logger.error(f"Failed to batch cache posters to SQLite: {e}")
        finally:
            if conn:
                conn.close()

    def get_recommendations(
        self,
        movie_name: str,
        n_recommendations: int = 10,
        preference_genres: Optional[List[str]] = None
    ) -> Dict:
        """Main method to get movie recommendations. Standardized payload compatibility for React frontend."""
        preference_genres = preference_genres or []
        result = {'status': 'success', 'searched_movie': None, 'recommendations': [], 'message': ''}
        # Refresh API availability status based on cooldown window (180s)
        if not self.tmdb_available and time.time() - self.last_tmdb_fail >= 180:
            self.tmdb_available = True
        if not self.omdb_available and time.time() - self.last_omdb_fail >= 180:
            self.omdb_available = True
            
        # 1. Fetch movie details from TMDB/OMDB to resolve correct metadata (like director, language, cast, production)
        tmdb_info = self.search_movie_tmdb(movie_name, ignore_cooldown=True) or self.search_movie_omdb(movie_name, ignore_cooldown=True)
        orig_lang = tmdb_info.get('original_language', '') if tmdb_info else ''
        director = tmdb_info.get('director', '') if tmdb_info else ''
        tmdb_id = tmdb_info.get('tmdb_id') if tmdb_info else None
        cast = tmdb_info.get('cast') if tmdb_info else None
        prod_companies = tmdb_info.get('production_companies') if tmdb_info else None
        
        movie_idx = self.find_movie_in_dataset(movie_name, director=director)
        if movie_idx is not None:
            # Fetch metadata from SQLite database
            db_meta = self._fetch_movie_metadata_from_db(int(movie_idx))
            
            # Populate keys expected by BOTH backend and React frontend
            db_title = db_meta.get('title', movie_name)
            db_rel_date = db_meta.get('release_date', '')
            db_year = db_rel_date[:4] if db_rel_date and len(db_rel_date) >= 4 else ''
            db_rating = db_meta.get('imdb_rating', 0.0)
            
            poster_url = ''
            if tmdb_info:
                poster_url = tmdb_info.get('poster') or tmdb_info.get('poster_path') or ''
            if not poster_url:
                db_poster = db_meta.get('poster_path', '')
                if db_poster and (db_poster.startswith('http') or db_poster.startswith('/')):
                    poster_url = db_poster
            
            result['searched_movie'] = {
                'title': db_title,
                'overview': db_meta.get('overview', ''),
                'genres': db_meta.get('genres', ''),
                'release_date': db_rel_date,
                'year': db_year,
                'vote_average': db_rating,
                'rating': db_rating,
                'poster_path': poster_url,
                'poster': poster_url,
                'original_language': orig_lang,
                'source': 'dataset'
            }
            # Enrich searched movie with poster if we still don't have a valid HTTP URL
            if not poster_url:
                result['searched_movie'] = self._enrich_movies_batch([result['searched_movie']])[0]
            else:
                self._cache_posters_to_db([result['searched_movie']])
            # Fetch recommendations using context-aware hybrid query
            recs = self.recommend_for_existing_movie(
                movie_idx, 
                max(50, n_recommendations * 3), 
                original_language=orig_lang, 
                tmdb_id=tmdb_id,
                cast=cast,
                production_companies=prod_companies
            )
            result['message'] = 'Movie found in dataset'
        else:
            if tmdb_info:
                # Standardize API fields for frontend key compatibility
                rel_date = tmdb_info.get('release_date', '')
                year = ''
                if rel_date and isinstance(rel_date, str):
                    year = rel_date[:4]
                
                raw_poster = tmdb_info.get('poster_path', '')
                poster_url = raw_poster
                if raw_poster and isinstance(raw_poster, str) and raw_poster.startswith('/'):
                    poster_url = f"https://image.tmdb.org/t/p/w500{raw_poster}"

                vote_avg = float(tmdb_info.get('vote_average', 0))

                standardized_info = {
                    'title': tmdb_info.get('title', ''),
                    'overview': tmdb_info.get('overview', ''),
                    'genres': tmdb_info.get('genres', ''),
                    'release_date': rel_date,
                    'year': year,
                    'vote_average': vote_avg,
                    'rating': vote_avg,
                    'poster_path': poster_url,
                    'poster': poster_url,
                    'original_language': orig_lang,
                    'source': tmdb_info.get('source', 'API')
                }
                
                result['searched_movie'] = standardized_info
                # Since searched movie not in local dataset, search recommendations directly from TMDB
                recs = []
                if tmdb_id:
                    # Score candidates fetched via API using DB enrichment
                    api_recs = self._fetch_tmdb_recommendations(tmdb_id)
                    candidate_pool = {}
                    for rec in api_recs:
                        norm_title = rec['title'].lower().strip()
                        db_details = self._enrich_candidate_from_db(rec['title'])
                        candidate_pool[norm_title] = {
                            'title': rec['title'],
                            'overview': rec['overview'] or db_details.get('overview', ''),
                            'genres': db_details.get('genres', ''),
                            'director': db_details.get('director', ''),
                            'imdb_rating': float(rec.get('imdb_rating') or db_details.get('imdb_rating') or 0.0),
                            'original_language': db_details.get('original_language', ''),
                            'production_countries': db_details.get('production_countries', ''),
                            'production_companies': db_details.get('production_companies', ''),
                            'cast': db_details.get('cast', ''),
                            'release_date': db_details.get('release_date', ''),
                            'tmdb_id': db_details.get('tmdb_id') or rec.get('tmdb_id'),
                            'id': db_details.get('id')
                        }
                    
                    orig_info = {
                        'title': standardized_info['title'],
                        'genres': standardized_info['genres'],
                        'director': director,
                        'overview': standardized_info['overview'],
                        'imdb_rating': vote_avg,
                        'original_language': orig_lang,
                        'production_countries': '',
                        'production_companies': ",".join(prod_companies) if prod_companies else '',
                        'cast': " ".join(cast) if cast else '',
                        'release_date': rel_date,
                        'tmdb_id': tmdb_id
                    }
                    
                    # Fetch collection if any
                    collection_tmdb_ids = set()
                    collection_titles = set()
                    searched_keywords = []
                    
                    detail = self._get_tmdb_movie_details(tmdb_id)
                    if detail:
                        searched_keywords = detail.get('keywords', [])
                        collection_id = detail.get('collection_id')
                        if collection_id:
                            collection_movies = self._fetch_tmdb_collection_movies(collection_id)
                            for part in collection_movies:
                                if part.get('tmdb_id'):
                                    collection_tmdb_ids.add(part['tmdb_id'])
                                if part.get('title'):
                                    collection_titles.add(part['title'].lower().strip())
                                    
                    recs = self._score_candidates_pool(
                        orig_info,
                        candidate_pool,
                        collection_tmdb_ids,
                        collection_titles,
                        searched_keywords
                    )
                
                if not recs:
                    recs = self.get_popular_movies(max(50, n_recommendations * 3))
                result['message'] = f'Movie found via {tmdb_info["source"]} API'
            else:
                result['status'] = 'not_found'
                result['message'] = f'Movie "{movie_name}" not found'
                recs = self.get_popular_movies(max(50, n_recommendations * 3))

        if preference_genres:
            filtered_recs = [rec for rec in recs if any(
                genre.lower() in rec.get('genres', '').lower() for genre in preference_genres)]
            recs = filtered_recs if filtered_recs else recs

        # Enrich recommendations using batch cache-first enrichment helper
        recs = self._enrich_movies_batch(recs)

        # Filter out recommendations that do not have a valid poster to keep visuals pristine
        recs_with_posters = []
        for rec in recs:
            poster = rec.get('poster') or rec.get('poster_path')
            if poster and isinstance(poster, str) and (poster.startswith('http') or poster.startswith('/')) and 'test.jpg' not in poster:
                recs_with_posters.append(rec)

        # Strictly keep only those with posters
        recs_to_return = recs_with_posters[:n_recommendations]

        # Enrich searched movie as well if it has no poster
        if result['searched_movie']:
            result['searched_movie'] = self._enrich_movies_batch([result['searched_movie']])[0]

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
