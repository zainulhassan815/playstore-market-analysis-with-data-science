"""Generate figures for presentation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.database import Database

# Setup
plt.style.use('seaborn-v0_8-whitegrid')
output_dir = Path('analysis/figures')
output_dir.mkdir(exist_ok=True)

# Load data
db = Database('data/playstore.db')
apps_df = db.get_apps_df()
reviews_df = db.get_reviews_df()

print(f"Loaded {len(apps_df)} apps and {len(reviews_df)} reviews")

# 1. Rating Distribution
fig, ax = plt.subplots(figsize=(8, 5))
scores = apps_df['score'].dropna()
ax.hist(scores, bins=20, color='#3498db', edgecolor='white', alpha=0.8)
ax.axvline(scores.mean(), color='#e74c3c', linestyle='--', linewidth=2, label=f'Mean: {scores.mean():.2f}')
ax.set_xlabel('Rating', fontsize=12)
ax.set_ylabel('Number of Apps', fontsize=12)
ax.set_title('Distribution of App Ratings', fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(output_dir / 'rating_distribution.png', dpi=150)
plt.close()
print("Saved: rating_distribution.png")

# 2. Genre Distribution
fig, ax = plt.subplots(figsize=(10, 6))
genre_counts = apps_df['genre'].value_counts().head(10)
colors = plt.cm.Paired(np.linspace(0, 1, len(genre_counts)))
bars = ax.barh(genre_counts.index[::-1], genre_counts.values[::-1], color=colors)
ax.set_xlabel('Number of Apps', fontsize=12)
ax.set_title('Top 10 App Genres', fontsize=14, fontweight='bold')
for bar in bars:
    width = bar.get_width()
    ax.text(width + 0.5, bar.get_y() + bar.get_height()/2, f'{int(width)}', va='center')
plt.tight_layout()
plt.savefig(output_dir / 'genre_distribution.png', dpi=150)
plt.close()
print("Saved: genre_distribution.png")

# 3. Rating vs Installs
fig, ax = plt.subplots(figsize=(8, 5))
sample = apps_df.dropna(subset=['score', 'real_installs']).copy()
sample = sample[sample['real_installs'] > 0]
ax.scatter(sample['real_installs'], sample['score'], alpha=0.6, c='#3498db', s=50)
ax.set_xscale('log')
ax.set_xlabel('Installs (log scale)', fontsize=12)
ax.set_ylabel('Rating', fontsize=12)
ax.set_title('Rating vs Installs', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'rating_vs_installs.png', dpi=150)
plt.close()
print("Saved: rating_vs_installs.png")

# 4. Review Distribution
fig, ax = plt.subplots(figsize=(8, 5))
rating_counts = reviews_df['score'].value_counts().sort_index()
colors = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#27ae60']
bars = ax.bar(rating_counts.index, rating_counts.values, color=colors, edgecolor='white')
ax.set_xlabel('Star Rating', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title('Distribution of Review Ratings', fontsize=14, fontweight='bold')
total = rating_counts.sum()
for bar, count in zip(bars, rating_counts.values):
    pct = count / total * 100
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + total*0.01,
            f'{pct:.0f}%', ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.savefig(output_dir / 'review_distribution.png', dpi=150)
plt.close()
print("Saved: review_distribution.png")

# 5. Sentiment by Rating
from src.sentiment import SentimentAnalyzer
analyzer = SentimentAnalyzer()
reviews_sample = reviews_df.head(2000).copy()
reviews_with_sentiment = analyzer.batch_analyze(reviews_sample)

fig, ax = plt.subplots(figsize=(8, 5))
sentiment_by_rating = reviews_with_sentiment.groupby('score')['polarity'].mean()
colors = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#27ae60']
ax.bar(sentiment_by_rating.index, sentiment_by_rating.values, color=colors, edgecolor='white')
ax.axhline(0, color='gray', linestyle='--')
ax.set_xlabel('Star Rating', fontsize=12)
ax.set_ylabel('Average Sentiment', fontsize=12)
ax.set_title('Sentiment Polarity by Star Rating', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'sentiment_by_rating.png', dpi=150)
plt.close()
print("Saved: sentiment_by_rating.png")

# 6. Confusion Matrix (Naive Bayes)
reviews_ml = reviews_df[reviews_df['score'].isin([1, 2, 4, 5])].copy()
reviews_ml['sentiment'] = (reviews_ml['score'] >= 4).astype(int)
reviews_ml = reviews_ml.dropna(subset=['content'])
if len(reviews_ml) > 2000:
    reviews_ml = reviews_ml.sample(2000, random_state=42)

X_text = reviews_ml['content'].values
y = reviews_ml['sentiment'].values
X_train, X_test, y_train, y_test = train_test_split(X_text, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)
y_pred = model.predict(X_test_tfidf)

fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'])
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual', fontsize=12)
ax.set_title('Sentiment Classification Results', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'confusion_matrix.png', dpi=150)
plt.close()
print("Saved: confusion_matrix.png")

# 7. Clusters
cluster_df = apps_df.dropna(subset=['score', 'real_installs']).copy()
cluster_df = cluster_df[cluster_df['real_installs'] > 0]
cluster_df['log_installs'] = np.log10(cluster_df['real_installs'])

cluster_cols = ['score', 'log_installs', 'ad_supported', 'in_app_purchases']
X = cluster_df[cluster_cols].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_df['cluster'] = kmeans.fit_predict(X_scaled)

# Name clusters
cluster_names = {}
for c in range(3):
    data = cluster_df[cluster_df['cluster'] == c]
    has_ads = data['ad_supported'].mean()
    has_iap = data['in_app_purchases'].mean()
    if has_ads > 0.7 and has_iap > 0.7:
        name = "Aggressive (Ads+IAP)"
    elif has_ads < 0.3 and has_iap > 0.5:
        name = "Premium (IAP)"
    elif has_ads > 0.5:
        name = "Ad-Supported"
    else:
        name = "Freemium"
    cluster_names[c] = name

cluster_df['strategy'] = cluster_df['cluster'].map(cluster_names)

fig, ax = plt.subplots(figsize=(8, 5))
colors = {'Premium (IAP)': '#3498db', 'Ad-Supported': '#e74c3c',
          'Aggressive (Ads+IAP)': '#9b59b6', 'Freemium': '#2ecc71'}
for strategy in cluster_df['strategy'].unique():
    mask = cluster_df['strategy'] == strategy
    ax.scatter(cluster_df.loc[mask, 'log_installs'], cluster_df.loc[mask, 'score'],
               label=strategy, alpha=0.6, c=colors.get(strategy, 'gray'), s=50)
ax.set_xlabel('Installs (log scale)', fontsize=12)
ax.set_ylabel('Rating', fontsize=12)
ax.set_title('App Monetization Strategies', fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(output_dir / 'clusters.png', dpi=150)
plt.close()
print("Saved: clusters.png")

print("\nAll figures generated!")
