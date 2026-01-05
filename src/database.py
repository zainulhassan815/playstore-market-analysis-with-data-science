"""Database module for storing scraped Play Store data."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Generator

import pandas as pd


class Database:
    """SQLite database for Play Store data storage."""

    def __init__(self, db_path: Path | str = "data/playstore.db") -> None:
        """Initialize database connection.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager for database connections."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """Initialize database schema."""
        with self._connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS apps (
                    app_id TEXT PRIMARY KEY,
                    title TEXT,
                    description TEXT,
                    summary TEXT,
                    score REAL,
                    ratings INTEGER,
                    reviews_count INTEGER,
                    real_installs INTEGER,
                    installs TEXT,
                    price REAL,
                    free INTEGER,
                    currency TEXT,
                    developer TEXT,
                    developer_email TEXT,
                    developer_website TEXT,
                    genre TEXT,
                    genre_id TEXT,
                    category TEXT,
                    content_rating TEXT,
                    released TEXT,
                    updated TEXT,
                    version TEXT,
                    contains_ads INTEGER,
                    ad_supported INTEGER,
                    in_app_purchases INTEGER,
                    screenshot_count INTEGER,
                    has_video INTEGER,
                    collection_source TEXT,
                    collected_at TEXT,
                    raw_data TEXT
                );

                CREATE TABLE IF NOT EXISTS reviews (
                    review_id TEXT PRIMARY KEY,
                    app_id TEXT,
                    content TEXT,
                    score INTEGER,
                    thumbs_up INTEGER,
                    review_created_at TEXT,
                    reply_content TEXT,
                    replied_at TEXT,
                    app_version TEXT,
                    collected_at TEXT,
                    FOREIGN KEY (app_id) REFERENCES apps(app_id)
                );

                CREATE TABLE IF NOT EXISTS collection_progress (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_type TEXT,
                    source_id TEXT,
                    last_app_index INTEGER DEFAULT 0,
                    total_apps INTEGER DEFAULT 0,
                    completed INTEGER DEFAULT 0,
                    started_at TEXT,
                    updated_at TEXT,
                    UNIQUE(source_type, source_id)
                );

                CREATE INDEX IF NOT EXISTS idx_apps_genre ON apps(genre);
                CREATE INDEX IF NOT EXISTS idx_apps_category ON apps(category);
                CREATE INDEX IF NOT EXISTS idx_apps_score ON apps(score);
                CREATE INDEX IF NOT EXISTS idx_reviews_app_id ON reviews(app_id);
                CREATE INDEX IF NOT EXISTS idx_reviews_score ON reviews(score);
            """)

    def insert_app(self, app_data: dict[str, Any], source: str) -> bool:
        """Insert or update an app record.

        Args:
            app_data: App data from scraper
            source: Collection source identifier

        Returns:
            True if inserted, False if already exists
        """
        import json

        with self._connection() as conn:
            try:
                conn.execute("""
                    INSERT OR REPLACE INTO apps (
                        app_id, title, description, summary, score, ratings,
                        reviews_count, real_installs, installs, price, free,
                        currency, developer, developer_email, developer_website,
                        genre, genre_id, category, content_rating, released,
                        updated, version, contains_ads, ad_supported,
                        in_app_purchases, screenshot_count, has_video,
                        collection_source, collected_at, raw_data
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    app_data.get("appId"),
                    app_data.get("title"),
                    app_data.get("description"),
                    app_data.get("summary"),
                    app_data.get("score"),
                    app_data.get("ratings"),
                    app_data.get("reviews"),
                    app_data.get("realInstalls"),
                    app_data.get("installs"),
                    app_data.get("price", 0),
                    1 if app_data.get("free", True) else 0,
                    app_data.get("currency"),
                    app_data.get("developer"),
                    app_data.get("developerEmail"),
                    app_data.get("developerWebsite"),
                    app_data.get("genre"),
                    app_data.get("genreId"),
                    app_data.get("category"),
                    app_data.get("contentRating"),
                    app_data.get("released"),
                    app_data.get("updated"),
                    app_data.get("version"),
                    1 if app_data.get("containsAds") else 0,
                    1 if app_data.get("adSupported") else 0,
                    1 if app_data.get("offersIAP") else 0,
                    len(app_data.get("screenshots", [])),
                    1 if app_data.get("video") else 0,
                    source,
                    datetime.now().isoformat(),
                    json.dumps(app_data),
                ))
                return True
            except sqlite3.IntegrityError:
                return False

    def insert_reviews(self, app_id: str, reviews: list[dict[str, Any]]) -> int:
        """Insert reviews for an app.

        Args:
            app_id: App ID
            reviews: List of review data

        Returns:
            Number of reviews inserted
        """
        inserted = 0
        with self._connection() as conn:
            for review in reviews:
                try:
                    conn.execute("""
                        INSERT OR IGNORE INTO reviews (
                            review_id, app_id, content, score, thumbs_up,
                            review_created_at, reply_content, replied_at,
                            app_version, collected_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        review.get("reviewId"),
                        app_id,
                        review.get("content"),
                        review.get("score"),
                        review.get("thumbsUpCount", 0),
                        review.get("at").isoformat() if review.get("at") else None,
                        review.get("replyContent"),
                        review.get("repliedAt").isoformat() if review.get("repliedAt") else None,
                        review.get("reviewCreatedVersion"),
                        datetime.now().isoformat(),
                    ))
                    if conn.total_changes:
                        inserted += 1
                except (sqlite3.IntegrityError, AttributeError):
                    continue
        return inserted

    def get_progress(self, source_type: str, source_id: str) -> dict[str, Any] | None:
        """Get collection progress for a source.

        Args:
            source_type: Type of source (e.g., 'collection', 'category')
            source_id: Source identifier

        Returns:
            Progress dict or None
        """
        with self._connection() as conn:
            row = conn.execute("""
                SELECT * FROM collection_progress
                WHERE source_type = ? AND source_id = ?
            """, (source_type, source_id)).fetchone()
            return dict(row) if row else None

    def update_progress(
        self,
        source_type: str,
        source_id: str,
        last_index: int,
        total: int,
        completed: bool = False,
    ) -> None:
        """Update collection progress.

        Args:
            source_type: Type of source
            source_id: Source identifier
            last_index: Last processed index
            total: Total items
            completed: Whether collection is complete
        """
        now = datetime.now().isoformat()
        with self._connection() as conn:
            conn.execute("""
                INSERT INTO collection_progress (
                    source_type, source_id, last_app_index, total_apps,
                    completed, started_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_type, source_id) DO UPDATE SET
                    last_app_index = excluded.last_app_index,
                    total_apps = excluded.total_apps,
                    completed = excluded.completed,
                    updated_at = excluded.updated_at
            """, (source_type, source_id, last_index, total, 1 if completed else 0, now, now))

    def app_exists(self, app_id: str) -> bool:
        """Check if an app already exists in the database."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM apps WHERE app_id = ?", (app_id,)
            ).fetchone()
            return row is not None

    def get_app_ids(self) -> set[str]:
        """Get all app IDs in database."""
        with self._connection() as conn:
            rows = conn.execute("SELECT app_id FROM apps").fetchall()
            return {row[0] for row in rows}

    def get_apps_df(self) -> pd.DataFrame:
        """Get all apps as DataFrame."""
        with self._connection() as conn:
            return pd.read_sql_query("SELECT * FROM apps", conn)

    def get_reviews_df(self) -> pd.DataFrame:
        """Get all reviews as DataFrame."""
        with self._connection() as conn:
            return pd.read_sql_query("SELECT * FROM reviews", conn)

    def get_stats(self) -> dict[str, Any]:
        """Get database statistics."""
        with self._connection() as conn:
            apps_count = conn.execute("SELECT COUNT(*) FROM apps").fetchone()[0]
            reviews_count = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
            categories = conn.execute(
                "SELECT DISTINCT genre FROM apps WHERE genre IS NOT NULL"
            ).fetchall()

            return {
                "apps": apps_count,
                "reviews": reviews_count,
                "categories": [r[0] for r in categories],
            }
