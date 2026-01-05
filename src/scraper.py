"""Data collection module for scraping Google Play Store."""

import time
from pathlib import Path
from typing import Any

from google_play_scraper import Sort, app, reviews, search

from src.database import Database

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# Search queries for each category to get diverse results
CATEGORY_SEARCH_QUERIES: dict[str, list[str]] = {
    "productivity": [
        "productivity apps",
        "best productivity tools",
        "task management app",
        "note taking app",
        "calendar planner",
    ],
    "health_fitness": [
        "fitness tracker app",
        "workout app",
        "health app",
        "diet tracker",
        "meditation app",
    ],
    "education": [
        "education app",
        "learning app",
        "language learning",
        "kids education",
        "online courses",
    ],
    "finance": [
        "finance app",
        "budget tracker",
        "money management",
        "investment app",
        "expense tracker",
    ],
    "game_casual": [
        "casual games",
        "puzzle games",
        "offline games",
        "free games",
        "addictive games",
    ],
    "business": [
        "business apps",
        "office apps",
        "document scanner",
        "pdf reader",
    ],
    "social": [
        "social media apps",
        "messaging apps",
        "chat apps",
    ],
    "entertainment": [
        "entertainment apps",
        "streaming apps",
        "video apps",
        "music apps",
    ],
}


class PlayStoreScraper:
    """Improved scraper with database storage and progress tracking."""

    def __init__(
        self,
        db_path: Path | str = "data/playstore.db",
        delay: float = 1.0,
        country: str = "us",
        lang: str = "en",
    ) -> None:
        """Initialize the scraper.

        Args:
            db_path: Path to SQLite database
            delay: Delay between requests in seconds
            country: Country code for Play Store
            lang: Language code for results
        """
        self.db = Database(db_path)
        self.delay = delay
        self.country = country
        self.lang = lang
        self._existing_apps: set[str] | None = None

    @property
    def existing_apps(self) -> set[str]:
        """Cached set of existing app IDs."""
        if self._existing_apps is None:
            self._existing_apps = self.db.get_app_ids()
        return self._existing_apps

    def _progress_bar(self, iterable: Any, total: int, desc: str) -> Any:
        """Wrap iterable with progress bar if tqdm available."""
        if HAS_TQDM:
            return tqdm(iterable, total=total, desc=desc, ncols=80)
        return iterable

    def _sleep(self, multiplier: float = 1.0) -> None:
        """Sleep with rate limiting."""
        time.sleep(self.delay * multiplier)

    def search_apps(self, query: str, n_hits: int = 100) -> list[dict[str, Any]]:
        """Search for apps by query.

        Args:
            query: Search query
            n_hits: Number of results

        Returns:
            List of app results
        """
        results = search(query, n_hits=n_hits, country=self.country, lang=self.lang)
        self._sleep()
        return results

    def get_category_apps(
        self,
        category_key: str,
        count: int = 100,
    ) -> list[dict[str, Any]]:
        """Get apps from a specific category using search.

        Args:
            category_key: Category key from CATEGORY_IDS
            count: Number of apps to fetch

        Returns:
            List of app results
        """
        # Map category to effective search queries
        search_queries = CATEGORY_SEARCH_QUERIES.get(
            category_key,
            [category_key.replace("_", " ") + " apps"]
        )

        all_results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for query in search_queries:
            if len(all_results) >= count:
                break

            results = self.search_apps(query, n_hits=min(count, 50))
            for r in results:
                app_id = r.get("appId")
                if app_id and app_id not in seen_ids:
                    seen_ids.add(app_id)
                    all_results.append(r)

        return all_results[:count]

    def get_app_details(self, app_id: str) -> dict[str, Any] | None:
        """Get detailed app information.

        Args:
            app_id: App package ID

        Returns:
            App details dict or None
        """
        try:
            details = app(app_id, lang=self.lang, country=self.country)
            self._sleep(0.5)
            return details
        except Exception as e:
            print(f"  Error fetching {app_id}: {e}")
            return None

    def get_app_reviews(
        self,
        app_id: str,
        count: int = 100,
        sort: Sort = Sort.NEWEST,
    ) -> list[dict[str, Any]]:
        """Collect reviews for an app.

        Args:
            app_id: App package ID
            count: Number of reviews
            sort: Sort order

        Returns:
            List of reviews
        """
        all_reviews: list[dict[str, Any]] = []

        try:
            result, token = reviews(
                app_id,
                lang=self.lang,
                country=self.country,
                count=min(count, 200),
                sort=sort,
            )
            all_reviews.extend(result)

            while token and len(all_reviews) < count:
                result, token = reviews(
                    app_id,
                    lang=self.lang,
                    country=self.country,
                    count=min(200, count - len(all_reviews)),
                    continuation_token=token,
                )
                all_reviews.extend(result)
                self._sleep(0.3)

        except Exception as e:
            print(f"  Error fetching reviews for {app_id}: {e}")

        return all_reviews[:count]

    def collect_from_category(
        self,
        category_key: str,
        apps_count: int = 100,
        reviews_per_app: int = 100,
        skip_existing: bool = True,
    ) -> dict[str, int]:
        """Collect apps and reviews from a category.

        Args:
            category_key: Key from CATEGORY_SEARCH_QUERIES
            apps_count: Number of apps to collect
            reviews_per_app: Reviews per app
            skip_existing: Skip apps already in database

        Returns:
            Stats dict with counts
        """
        source = f"category:{category_key}"

        print(f"\n{'='*60}")
        print(f"Category: {category_key}")
        print(f"{'='*60}")

        # Check for existing progress
        progress = self.db.get_progress("category", category_key)
        start_index = progress["last_app_index"] if progress else 0

        # Get apps from category
        print(f"Fetching app list...")
        app_results = self.get_category_apps(category_key, count=apps_count)

        if not app_results:
            print("No apps found")
            return {"apps": 0, "reviews": 0, "skipped": 0}

        stats = {"apps": 0, "reviews": 0, "skipped": 0}

        # Process apps
        app_list = list(enumerate(app_results))
        if start_index > 0:
            print(f"Resuming from index {start_index}")
            app_list = app_list[start_index:]

        for i, result in self._progress_bar(app_list, len(app_list), "Collecting"):
            app_id = result.get("appId")
            if not app_id:
                continue

            # Skip if already exists
            if skip_existing and app_id in self.existing_apps:
                stats["skipped"] += 1
                continue

            # Get full details
            details = self.get_app_details(app_id)
            if not details:
                continue

            # Save to database
            self.db.insert_app(details, source)
            self.existing_apps.add(app_id)
            stats["apps"] += 1

            # Get reviews
            if reviews_per_app > 0:
                app_reviews = self.get_app_reviews(app_id, count=reviews_per_app)
                inserted = self.db.insert_reviews(app_id, app_reviews)
                stats["reviews"] += inserted

            # Update progress
            self.db.update_progress("category", category_key, i + 1, len(app_results))

        # Mark complete
        self.db.update_progress("category", category_key, len(app_results), len(app_results), True)

        print(f"Collected: {stats['apps']} apps, {stats['reviews']} reviews, {stats['skipped']} skipped")
        return stats

    def collect_from_search(
        self,
        queries: list[str],
        apps_per_query: int = 50,
        reviews_per_app: int = 100,
        skip_existing: bool = True,
    ) -> dict[str, int]:
        """Collect apps using search queries.

        Args:
            queries: List of search queries
            apps_per_query: Apps to collect per query
            reviews_per_app: Reviews per app
            skip_existing: Skip existing apps

        Returns:
            Stats dict
        """
        stats = {"apps": 0, "reviews": 0, "skipped": 0}

        for query in queries:
            print(f"\n{'='*60}")
            print(f"Search: {query}")
            print(f"{'='*60}")

            results = self.search_apps(query, n_hits=apps_per_query)

            for result in self._progress_bar(results, len(results), "Collecting"):
                app_id = result.get("appId")
                if not app_id:
                    continue

                if skip_existing and app_id in self.existing_apps:
                    stats["skipped"] += 1
                    continue

                details = self.get_app_details(app_id)
                if not details:
                    continue

                self.db.insert_app(details, f"search:{query}")
                self.existing_apps.add(app_id)
                stats["apps"] += 1

                if reviews_per_app > 0:
                    app_reviews = self.get_app_reviews(app_id, count=reviews_per_app)
                    inserted = self.db.insert_reviews(app_id, app_reviews)
                    stats["reviews"] += inserted

            print(f"Query done: {stats['apps']} apps total")

        return stats

    def collect_full_dataset(
        self,
        categories: list[str] | None = None,
        apps_per_category: int = 100,
        reviews_per_app: int = 100,
        include_searches: bool = True,
    ) -> dict[str, int]:
        """Collect a full dataset for analysis.

        Args:
            categories: List of category keys (or None for defaults)
            apps_per_category: Apps per category
            reviews_per_app: Reviews per app
            include_searches: Also run search queries

        Returns:
            Total stats
        """
        if categories is None:
            categories = [
                "productivity",
                "health_fitness",
                "education",
                "finance",
                "game_casual",
            ]

        total_stats = {"apps": 0, "reviews": 0, "skipped": 0}

        # Collect from categories
        for category in categories:
            stats = self.collect_from_category(
                category,
                apps_count=apps_per_category,
                reviews_per_app=reviews_per_app,
            )
            for key in total_stats:
                total_stats[key] += stats[key]

        # Additional search queries for diversity
        if include_searches:
            extra_queries = [
                "best productivity apps 2024",
                "top rated fitness apps",
                "popular education apps",
                "money management apps",
                "addictive casual games",
            ]
            stats = self.collect_from_search(
                extra_queries,
                apps_per_query=30,
                reviews_per_app=reviews_per_app,
            )
            for key in total_stats:
                total_stats[key] += stats[key]

        print(f"\n{'='*60}")
        print("COLLECTION COMPLETE")
        print(f"{'='*60}")
        print(f"Total apps: {total_stats['apps']}")
        print(f"Total reviews: {total_stats['reviews']}")
        print(f"Skipped (existing): {total_stats['skipped']}")

        # Show database stats
        db_stats = self.db.get_stats()
        print(f"\nDatabase totals:")
        print(f"  Apps: {db_stats['apps']}")
        print(f"  Reviews: {db_stats['reviews']}")

        return total_stats

    def get_stats(self) -> dict[str, Any]:
        """Get current collection statistics."""
        return self.db.get_stats()

    def export_to_csv(self, output_dir: Path | str = "data/processed") -> None:
        """Export database to CSV files.

        Args:
            output_dir: Output directory
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        apps_df = self.db.get_apps_df()
        reviews_df = self.db.get_reviews_df()

        apps_df.to_csv(output_dir / "apps_from_db.csv", index=False)
        reviews_df.to_csv(output_dir / "reviews_from_db.csv", index=False)

        print(f"Exported to {output_dir}")
        print(f"  Apps: {len(apps_df)}")
        print(f"  Reviews: {len(reviews_df)}")
