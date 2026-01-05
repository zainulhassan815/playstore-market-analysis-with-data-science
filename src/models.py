"""Machine learning models for app analysis."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


@dataclass
class ModelResults:
    """Container for model evaluation results."""

    model_name: str
    metrics: dict[str, float]
    predictions: np.ndarray | None = None
    model: Any = None


class AppModels:
    """Machine learning models for Play Store app analysis."""

    def __init__(self, random_state: int = 42) -> None:
        """Initialize models.

        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.scaler = StandardScaler()

    def prepare_regression_data(
        self,
        df: pd.DataFrame,
        target_col: str = "score",
        feature_cols: list[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Prepare data for regression model.

        Args:
            df: DataFrame with features
            target_col: Target column name
            feature_cols: Feature columns to use

        Returns:
            Tuple of (X, y, feature_names)
        """
        if feature_cols is None:
            feature_cols = [
                "price", "realInstalls", "ratings", "description_length",
                "screenshot_count", "days_since_update", "developer_app_count",
            ]

        available = [c for c in feature_cols if c in df.columns]

        # Remove rows with missing target
        clean_df = df.dropna(subset=[target_col])
        clean_df = clean_df.dropna(subset=available)

        X = clean_df[available].values
        y = clean_df[target_col].values

        return X, y, available

    def train_rating_predictor(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
        test_size: float = 0.2,
    ) -> ModelResults:
        """Train linear regression model to predict app ratings.

        Args:
            X: Feature matrix
            y: Target ratings
            feature_names: Names of features
            test_size: Fraction of data for testing

        Returns:
            ModelResults with metrics and model
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Train model
        model = LinearRegression()
        model.fit(X_train_scaled, y_train)

        # Predictions
        y_pred = model.predict(X_test_scaled)

        # Metrics
        metrics = {
            "r2": r2_score(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
            "mae": mean_absolute_error(y_test, y_pred),
        }

        # Feature importance
        feature_importance = dict(zip(feature_names, model.coef_))

        print("=" * 50)
        print("LINEAR REGRESSION - Rating Predictor")
        print("=" * 50)
        print(f"R² Score: {metrics['r2']:.4f}")
        print(f"RMSE: {metrics['rmse']:.4f}")
        print(f"MAE: {metrics['mae']:.4f}")
        print("\nFeature Coefficients:")
        for name, coef in sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True):
            print(f"  {name}: {coef:.4f}")

        return ModelResults(
            model_name="LinearRegression",
            metrics=metrics,
            predictions=y_pred,
            model=model,
        )

    def prepare_classification_data(
        self,
        df: pd.DataFrame,
        rating_threshold: float = 4.0,
        install_threshold: int = 100000,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Prepare data for success classification.

        Args:
            df: DataFrame with features
            rating_threshold: Minimum rating for "successful"
            install_threshold: Minimum installs for "successful"

        Returns:
            Tuple of (X, y, feature_names)
        """
        feature_cols = [
            "price", "description_length", "screenshot_count",
            "days_since_update", "avg_sentiment", "positive_ratio",
        ]

        available = [c for c in feature_cols if c in df.columns]

        clean_df = df.dropna(subset=available + ["score", "realInstalls"])

        # Create target variable
        y = (
            (clean_df["score"] >= rating_threshold) &
            (clean_df["realInstalls"] >= install_threshold)
        ).astype(int).values

        X = clean_df[available].values

        return X, y, available

    def train_success_classifier(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
        k_values: list[int] | None = None,
        test_size: float = 0.2,
    ) -> ModelResults:
        """Train k-NN classifier for app success prediction.

        Args:
            X: Feature matrix
            y: Binary target (1=successful, 0=struggling)
            feature_names: Names of features
            k_values: List of k values to try
            test_size: Fraction for testing

        Returns:
            ModelResults with best model
        """
        if k_values is None:
            k_values = [3, 5, 7, 9, 11]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Find best k using cross-validation
        best_k = k_values[0]
        best_score = 0

        print("=" * 50)
        print("k-NN CLASSIFIER - Success Predictor")
        print("=" * 50)
        print("\nCross-validation scores for different k:")

        for k in k_values:
            knn = KNeighborsClassifier(n_neighbors=k)
            cv_scores = cross_val_score(knn, X_train_scaled, y_train, cv=5)
            mean_score = cv_scores.mean()
            print(f"  k={k}: {mean_score:.4f} (+/- {cv_scores.std() * 2:.4f})")

            if mean_score > best_score:
                best_score = mean_score
                best_k = k

        print(f"\nBest k: {best_k}")

        # Train final model with best k
        model = KNeighborsClassifier(n_neighbors=best_k)
        model.fit(X_train_scaled, y_train)

        # Predictions
        y_pred = model.predict(X_test_scaled)

        # Metrics
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "best_k": best_k,
        }

        print(f"\nTest Accuracy: {metrics['accuracy']:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["Struggling", "Successful"]))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        return ModelResults(
            model_name="KNeighborsClassifier",
            metrics=metrics,
            predictions=y_pred,
            model=model,
        )

    def train_market_segmentation(
        self,
        df: pd.DataFrame,
        n_clusters_range: tuple[int, int] = (2, 10),
        feature_cols: list[str] | None = None,
    ) -> tuple[ModelResults, pd.DataFrame]:
        """Train k-Means clustering for market segmentation.

        Args:
            df: DataFrame with features
            n_clusters_range: Range of clusters to try (min, max)
            feature_cols: Feature columns to use

        Returns:
            Tuple of (ModelResults, DataFrame with cluster labels)
        """
        if feature_cols is None:
            feature_cols = [
                "price", "score", "realInstalls", "days_since_update", "ratings",
            ]

        available = [c for c in feature_cols if c in df.columns]
        clean_df = df.dropna(subset=available).copy()

        X = clean_df[available].values
        X_scaled = self.scaler.fit_transform(X)

        # Find optimal k using elbow method and silhouette
        print("=" * 50)
        print("k-MEANS CLUSTERING - Market Segmentation")
        print("=" * 50)
        print("\nFinding optimal number of clusters...")

        inertias: list[float] = []
        silhouettes: list[float] = []

        for k in range(n_clusters_range[0], n_clusters_range[1] + 1):
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            kmeans.fit(X_scaled)
            inertias.append(kmeans.inertia_)
            sil_score = silhouette_score(X_scaled, kmeans.labels_)
            silhouettes.append(sil_score)
            print(f"  k={k}: Silhouette={sil_score:.4f}, Inertia={kmeans.inertia_:.0f}")

        # Choose k with best silhouette score
        best_k = n_clusters_range[0] + np.argmax(silhouettes)
        print(f"\nOptimal clusters (by silhouette): {best_k}")

        # Train final model
        model = KMeans(n_clusters=best_k, random_state=self.random_state, n_init=10)
        labels = model.fit_predict(X_scaled)

        clean_df["cluster"] = labels

        # Cluster profiles
        print("\nCluster Profiles:")
        cluster_profiles = clean_df.groupby("cluster")[available].mean()
        print(cluster_profiles.round(2))

        # Cluster sizes
        print("\nCluster Sizes:")
        print(clean_df["cluster"].value_counts().sort_index())

        metrics = {
            "n_clusters": best_k,
            "silhouette_score": silhouettes[best_k - n_clusters_range[0]],
            "inertia": model.inertia_,
        }

        return (
            ModelResults(
                model_name="KMeans",
                metrics=metrics,
                predictions=labels,
                model=model,
            ),
            clean_df,
        )

    def predict_rating(
        self,
        model: LinearRegression,
        features: dict[str, float],
        feature_names: list[str],
    ) -> float:
        """Predict rating for a new app.

        Args:
            model: Trained regression model
            features: Dictionary of feature values
            feature_names: Ordered list of feature names

        Returns:
            Predicted rating
        """
        X = np.array([[features.get(f, 0) for f in feature_names]])
        X_scaled = self.scaler.transform(X)
        prediction = model.predict(X_scaled)[0]
        return max(1.0, min(5.0, prediction))  # Clip to valid range

    def predict_success(
        self,
        model: KNeighborsClassifier,
        features: dict[str, float],
        feature_names: list[str],
    ) -> tuple[int, float]:
        """Predict success probability for a new app.

        Args:
            model: Trained k-NN model
            features: Dictionary of feature values
            feature_names: Ordered list of feature names

        Returns:
            Tuple of (prediction, probability)
        """
        X = np.array([[features.get(f, 0) for f in feature_names]])
        X_scaled = self.scaler.transform(X)
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0][1]
        return prediction, probability
