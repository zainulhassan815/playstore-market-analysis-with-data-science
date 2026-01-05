"""Sentiment analysis module for review analysis."""

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from textblob import TextBlob


class SentimentAnalyzer:
    """Analyzer for extracting insights from app reviews."""

    def __init__(self) -> None:
        """Initialize the sentiment analyzer."""
        self.stopwords: set[str] = {
            "the", "a", "an", "is", "it", "to", "and", "of", "for", "in", "on",
            "this", "that", "with", "i", "you", "app", "very", "just", "so",
            "but", "not", "my", "me", "be", "have", "was", "are", "its", "as",
            "can", "will", "do", "get", "all", "been", "has", "had", "or", "at",
            "they", "from", "what", "when", "how", "if", "your", "would", "there",
        }

    def analyze_sentiment(self, text: str) -> dict[str, float]:
        """Analyze sentiment of text.

        Args:
            text: Input text

        Returns:
            Dictionary with polarity and subjectivity
        """
        if not text or pd.isna(text):
            return {"polarity": 0.0, "subjectivity": 0.0}

        try:
            blob = TextBlob(str(text))
            return {
                "polarity": blob.sentiment.polarity,
                "subjectivity": blob.sentiment.subjectivity,
            }
        except Exception:
            return {"polarity": 0.0, "subjectivity": 0.0}

    def batch_analyze(self, reviews_df: pd.DataFrame) -> pd.DataFrame:
        """Analyze sentiment for all reviews.

        Args:
            reviews_df: DataFrame with 'content' column

        Returns:
            DataFrame with sentiment columns added
        """
        df = reviews_df.copy()

        sentiments = df["content"].apply(self.analyze_sentiment)
        df["polarity"] = sentiments.apply(lambda x: x["polarity"])
        df["subjectivity"] = sentiments.apply(lambda x: x["subjectivity"])

        # Categorize sentiment
        df["sentiment_label"] = pd.cut(
            df["polarity"],
            bins=[-1.01, -0.3, -0.05, 0.05, 0.3, 1.01],
            labels=["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"],
        )

        return df

    def get_sentiment_summary(self, reviews_df: pd.DataFrame) -> dict[str, Any]:
        """Get summary statistics for sentiment.

        Args:
            reviews_df: DataFrame with polarity column

        Returns:
            Dictionary with summary statistics
        """
        if "polarity" not in reviews_df.columns:
            reviews_df = self.batch_analyze(reviews_df)

        return {
            "mean_polarity": reviews_df["polarity"].mean(),
            "median_polarity": reviews_df["polarity"].median(),
            "std_polarity": reviews_df["polarity"].std(),
            "positive_pct": (reviews_df["polarity"] > 0.05).mean() * 100,
            "negative_pct": (reviews_df["polarity"] < -0.05).mean() * 100,
            "neutral_pct": (reviews_df["polarity"].abs() <= 0.05).mean() * 100,
            "mean_subjectivity": reviews_df["subjectivity"].mean(),
        }

    def extract_keywords(
        self,
        reviews_df: pd.DataFrame,
        rating_filter: int | None = None,
        top_n: int = 30,
        min_word_length: int = 3,
    ) -> list[tuple[str, int]]:
        """Extract most common keywords from reviews.

        Args:
            reviews_df: DataFrame with content column
            rating_filter: Filter to specific rating (1-5)
            top_n: Number of keywords to return
            min_word_length: Minimum word length

        Returns:
            List of (word, count) tuples
        """
        df = reviews_df.copy()
        if rating_filter is not None:
            df = df[df["score"] == rating_filter]

        text_col = "content_clean" if "content_clean" in df.columns else "content"

        all_words: list[str] = []
        for text in df[text_col].dropna():
            words = str(text).lower().split()
            words = [
                w for w in words
                if len(w) >= min_word_length and w not in self.stopwords and w.isalpha()
            ]
            all_words.extend(words)

        return Counter(all_words).most_common(top_n)

    def extract_phrases(
        self,
        reviews_df: pd.DataFrame,
        rating_filter: int | None = None,
        top_n: int = 20,
    ) -> list[tuple[str, int]]:
        """Extract common noun phrases from reviews.

        Args:
            reviews_df: DataFrame with content column
            rating_filter: Filter to specific rating
            top_n: Number of phrases to return

        Returns:
            List of (phrase, count) tuples
        """
        df = reviews_df.copy()
        if rating_filter is not None:
            df = df[df["score"] == rating_filter]

        all_phrases: list[str] = []
        for text in df["content"].dropna():
            try:
                blob = TextBlob(str(text))
                phrases = [phrase.lower() for phrase in blob.noun_phrases if len(phrase) > 3]
                all_phrases.extend(phrases)
            except Exception:
                continue

        return Counter(all_phrases).most_common(top_n)

    def get_complaints(self, reviews_df: pd.DataFrame, top_n: int = 20) -> list[tuple[str, int]]:
        """Extract common complaints from low-rated reviews.

        Args:
            reviews_df: DataFrame with content and score columns
            top_n: Number of complaints to return

        Returns:
            List of (keyword, count) tuples from 1-2 star reviews
        """
        low_rated = reviews_df[reviews_df["score"] <= 2]
        return self.extract_keywords(low_rated, top_n=top_n)

    def get_praises(self, reviews_df: pd.DataFrame, top_n: int = 20) -> list[tuple[str, int]]:
        """Extract common praises from high-rated reviews.

        Args:
            reviews_df: DataFrame with content and score columns
            top_n: Number of praises to return

        Returns:
            List of (keyword, count) tuples from 4-5 star reviews
        """
        high_rated = reviews_df[reviews_df["score"] >= 4]
        return self.extract_keywords(high_rated, top_n=top_n)

    def analyze_sentiment_trend(
        self,
        reviews_df: pd.DataFrame,
        time_col: str = "at",
        freq: str = "M",
    ) -> pd.DataFrame:
        """Analyze sentiment trends over time.

        Args:
            reviews_df: DataFrame with content and date columns
            time_col: Name of datetime column
            freq: Frequency for grouping ('D', 'W', 'M')

        Returns:
            DataFrame with time-based sentiment metrics
        """
        df = reviews_df.copy()

        if "polarity" not in df.columns:
            df = self.batch_analyze(df)

        df[time_col] = pd.to_datetime(df[time_col])

        trend = df.groupby(pd.Grouper(key=time_col, freq=freq)).agg(
            mean_polarity=("polarity", "mean"),
            review_count=("polarity", "count"),
            positive_pct=("polarity", lambda x: (x > 0.05).mean() * 100),
            mean_rating=("score", "mean"),
        ).reset_index()

        return trend

    def compare_apps(
        self,
        reviews_df: pd.DataFrame,
        app_ids: list[str],
    ) -> pd.DataFrame:
        """Compare sentiment across multiple apps.

        Args:
            reviews_df: DataFrame with reviews for multiple apps
            app_ids: List of app IDs to compare

        Returns:
            DataFrame with comparison metrics
        """
        df = reviews_df[reviews_df["appId"].isin(app_ids)].copy()

        if "polarity" not in df.columns:
            df = self.batch_analyze(df)

        comparison = df.groupby("appId").agg(
            mean_polarity=("polarity", "mean"),
            mean_rating=("score", "mean"),
            review_count=("polarity", "count"),
            positive_pct=("polarity", lambda x: (x > 0.05).mean() * 100),
            negative_pct=("polarity", lambda x: (x < -0.05).mean() * 100),
        ).reset_index()

        return comparison.sort_values("mean_polarity", ascending=False)

    def get_feature_requests(
        self,
        reviews_df: pd.DataFrame,
        top_n: int = 15,
    ) -> list[tuple[str, int]]:
        """Extract potential feature requests from reviews.

        Args:
            reviews_df: DataFrame with content column
            top_n: Number of results to return

        Returns:
            List of (phrase, count) tuples
        """
        request_keywords = [
            "please add", "would be nice", "wish", "need", "want",
            "should have", "missing", "add", "feature", "option",
        ]

        df = reviews_df.copy()
        text_col = "content_clean" if "content_clean" in df.columns else "content"

        # Filter to reviews that seem like feature requests
        mask = df[text_col].apply(
            lambda x: any(kw in str(x).lower() for kw in request_keywords)
        )
        request_reviews = df[mask]

        return self.extract_phrases(request_reviews, top_n=top_n)

    def generate_insights_report(
        self,
        reviews_df: pd.DataFrame,
        app_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate a comprehensive insights report.

        Args:
            reviews_df: DataFrame with reviews
            app_id: Specific app to analyze (or None for all)

        Returns:
            Dictionary with all insights
        """
        df = reviews_df.copy()
        if app_id:
            df = df[df["appId"] == app_id]

        if "polarity" not in df.columns:
            df = self.batch_analyze(df)

        return {
            "total_reviews": len(df),
            "sentiment_summary": self.get_sentiment_summary(df),
            "top_complaints": self.get_complaints(df, top_n=10),
            "top_praises": self.get_praises(df, top_n=10),
            "feature_requests": self.get_feature_requests(df, top_n=10),
            "rating_distribution": df["score"].value_counts().sort_index().to_dict(),
            "sentiment_by_rating": df.groupby("score")["polarity"].mean().to_dict(),
        }
