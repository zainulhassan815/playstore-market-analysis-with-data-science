"""Feature engineering module for creating derived features."""

from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
from textblob import TextBlob


class FeatureEngineer:
    """Feature engineering for Play Store data."""

    # Keywords for feature detection
    BUG_KEYWORDS: list[str] = [
        "bug", "crash", "freeze", "error", "broken", "fix", "glitch",
        "not working", "doesn't work", "won't open", "force close",
    ]

    FEATURE_REQUEST_KEYWORDS: list[str] = [
        "please add", "would be nice", "wish", "should have", "need",
        "want", "missing", "add option", "feature request",
    ]

    def __init__(self) -> None:
        """Initialize the feature engineer."""
        pass

    def engineer_app_features(
        self,
        apps_df: pd.DataFrame,
        reviews_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Create engineered features for apps.

        Args:
            apps_df: Preprocessed apps DataFrame
            reviews_df: Preprocessed reviews DataFrame (optional)

        Returns:
            DataFrame with new features
        """
        df = apps_df.copy()

        # Description features
        df["description_length"] = df["description"].str.len()
        df["description_word_count"] = df["description"].str.split().str.len()
        df["summary_length"] = df["summary"].str.len()

        # Title features
        df["title_length"] = df["title"].str.len()
        df["title_word_count"] = df["title"].str.split().str.len()

        # Update frequency (if we have release date)
        if "released" in df.columns and "updated" in df.columns:
            df["app_age_days"] = (pd.Timestamp.now() - pd.to_datetime(df["released"])).dt.days
            df["update_frequency"] = df["app_age_days"] / df.get("version", "1").apply(
                self._extract_version_number
            )

        # Screenshot and media features
        df["screenshot_count"] = df.get("screenshots", []).apply(
            lambda x: len(x) if isinstance(x, list) else 0
        )
        df["has_video"] = df.get("video", "").apply(lambda x: bool(x) if pd.notna(x) else False)

        # Rating features
        df["rating_to_reviews_ratio"] = df["ratings"] / (df["reviews"] + 1)
        df["high_rated"] = (df["score"] >= 4.0).astype(int)

        # Install to rating ratio (engagement metric)
        df["engagement_ratio"] = df["ratings"] / (df["realInstalls"] + 1)

        # Developer features (if available)
        if "developer" in df.columns:
            dev_counts = df["developer"].value_counts()
            df["developer_app_count"] = df["developer"].map(dev_counts)
            df["is_indie_developer"] = (df["developer_app_count"] <= 3).astype(int)

        # Category encoding
        if "genre" in df.columns:
            df["genre_encoded"] = pd.Categorical(df["genre"]).codes

        # Merge review-based features if reviews provided
        if reviews_df is not None:
            review_features = self._aggregate_review_features(reviews_df)
            df = df.merge(review_features, on="appId", how="left")

        return df

    def engineer_review_features(self, reviews_df: pd.DataFrame) -> pd.DataFrame:
        """Create engineered features for reviews.

        Args:
            reviews_df: Preprocessed reviews DataFrame

        Returns:
            DataFrame with new features
        """
        df = reviews_df.copy()

        # Sentiment analysis
        df["sentiment"] = df["content"].apply(self._get_sentiment)
        df["sentiment_category"] = pd.cut(
            df["sentiment"],
            bins=[-1, -0.1, 0.1, 1],
            labels=["Negative", "Neutral", "Positive"],
        )

        # Text complexity
        df["avg_word_length"] = df["content"].apply(self._avg_word_length)

        # Bug and feature detection
        df["mentions_bug"] = df["content_clean"].apply(
            lambda x: any(kw in str(x).lower() for kw in self.BUG_KEYWORDS)
        )
        df["is_feature_request"] = df["content_clean"].apply(
            lambda x: any(kw in str(x).lower() for kw in self.FEATURE_REQUEST_KEYWORDS)
        )

        # Rating alignment (does sentiment match rating?)
        df["sentiment_rating_aligned"] = (
            ((df["sentiment"] > 0) & (df["score"] >= 4)) |
            ((df["sentiment"] < 0) & (df["score"] <= 2)) |
            ((df["sentiment"].abs() <= 0.1) & (df["score"] == 3))
        ).astype(int)

        # Temporal features
        if "at" in df.columns:
            df["review_hour"] = pd.to_datetime(df["at"]).dt.hour
            df["review_dayofweek"] = pd.to_datetime(df["at"]).dt.dayofweek
            df["review_month"] = pd.to_datetime(df["at"]).dt.month

        # Helpfulness proxy
        df["is_helpful"] = (df["thumbsUpCount"] >= 5).astype(int)

        return df

    def _aggregate_review_features(self, reviews_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate review features by app.

        Args:
            reviews_df: Reviews DataFrame with engineered features

        Returns:
            DataFrame with one row per app
        """
        # Ensure sentiment exists
        if "sentiment" not in reviews_df.columns:
            reviews_df["sentiment"] = reviews_df["content"].apply(self._get_sentiment)

        if "mentions_bug" not in reviews_df.columns:
            reviews_df["mentions_bug"] = reviews_df.get("content_clean", reviews_df["content"]).apply(
                lambda x: any(kw in str(x).lower() for kw in self.BUG_KEYWORDS)
            )

        agg_features = reviews_df.groupby("appId").agg(
            avg_sentiment=("sentiment", "mean"),
            sentiment_std=("sentiment", "std"),
            positive_ratio=("sentiment", lambda x: (x > 0.1).mean()),
            negative_ratio=("sentiment", lambda x: (x < -0.1).mean()),
            avg_review_length=("review_length", "mean"),
            total_reviews=("reviewId", "count"),
            bug_mention_rate=("mentions_bug", "mean"),
            response_rate=("has_reply", "mean"),
            avg_thumbs_up=("thumbsUpCount", "mean"),
        ).reset_index()

        return agg_features

    def _get_sentiment(self, text: str) -> float:
        """Calculate sentiment polarity for text.

        Args:
            text: Input text

        Returns:
            Sentiment score between -1 and 1
        """
        if not text or pd.isna(text):
            return 0.0
        try:
            return TextBlob(str(text)).sentiment.polarity
        except Exception:
            return 0.0

    def _avg_word_length(self, text: str) -> float:
        """Calculate average word length.

        Args:
            text: Input text

        Returns:
            Average word length
        """
        if not text or pd.isna(text):
            return 0.0
        words = str(text).split()
        if not words:
            return 0.0
        return sum(len(w) for w in words) / len(words)

    def _extract_version_number(self, version: str) -> int:
        """Extract major version number.

        Args:
            version: Version string

        Returns:
            Major version number or 1
        """
        if pd.isna(version):
            return 1
        try:
            return max(1, int(str(version).split(".")[0]))
        except (ValueError, IndexError):
            return 1

    def extract_common_themes(
        self,
        reviews_df: pd.DataFrame,
        score_filter: int | None = None,
        top_n: int = 20,
    ) -> list[tuple[str, int]]:
        """Extract common words/themes from reviews.

        Args:
            reviews_df: Reviews DataFrame
            score_filter: Filter to specific rating (1-5) or None for all
            top_n: Number of top words to return

        Returns:
            List of (word, count) tuples
        """
        df = reviews_df.copy()
        if score_filter is not None:
            df = df[df["score"] == score_filter]

        # Common stopwords to exclude
        stopwords = {
            "the", "a", "an", "is", "it", "to", "and", "of", "for", "in", "on",
            "this", "that", "with", "i", "you", "app", "very", "just", "so",
            "but", "not", "my", "me", "be", "have", "was", "are", "its", "as",
        }

        all_words: list[str] = []
        for content in df["content_clean"].dropna():
            words = str(content).lower().split()
            words = [w for w in words if len(w) > 2 and w not in stopwords]
            all_words.extend(words)

        return Counter(all_words).most_common(top_n)

    def get_feature_matrix(
        self,
        apps_df: pd.DataFrame,
        feature_cols: list[str] | None = None,
    ) -> tuple[pd.DataFrame, list[str]]:
        """Get a clean feature matrix for ML models.

        Args:
            apps_df: Apps DataFrame with engineered features
            feature_cols: Specific columns to include (or None for defaults)

        Returns:
            Tuple of (feature matrix, feature names)
        """
        if feature_cols is None:
            feature_cols = [
                "price", "score", "ratings", "reviews", "realInstalls",
                "description_length", "screenshot_count", "has_video",
                "days_since_update", "developer_app_count",
                "avg_sentiment", "positive_ratio", "bug_mention_rate",
            ]

        # Filter to available columns
        available_cols = [c for c in feature_cols if c in apps_df.columns]

        X = apps_df[available_cols].copy()

        # Handle missing values
        X = X.fillna(X.median(numeric_only=True))

        # Convert boolean columns to int
        for col in X.select_dtypes(include=["bool"]).columns:
            X[col] = X[col].astype(int)

        return X, available_cols
