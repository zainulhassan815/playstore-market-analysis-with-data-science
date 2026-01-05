"""Generate professional figures for presentation."""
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

# Professional Blue Color Palette
COLORS = {
    'primary': '#1a365d',      # Dark navy
    'secondary': '#2b6cb0',    # Medium blue
    'accent': '#4299e1',       # Light blue
    'success': '#38a169',      # Green
    'warning': '#ecc94b',      # Yellow
    'danger': '#e53e3e',       # Red
    'gray': '#718096',         # Gray
    'light': '#e2e8f0',        # Light gray
}

# Rating colors (1-5 stars)
RATING_COLORS = ['#e53e3e', '#ed8936', '#ecc94b', '#48bb78', '#38a169']

# Set professional style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
    'axes.labelsize': 12,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': COLORS['gray'],
    'grid.color': COLORS['light'],
    'text.color': COLORS['primary'],
    'axes.labelcolor': COLORS['primary'],
    'xtick.color': COLORS['gray'],
    'ytick.color': COLORS['gray'],
})

output_dir = Path('analysis/figures')
output_dir.mkdir(exist_ok=True)

# Load data
db = Database('data/playstore.db')
apps_df = db.get_apps_df()
reviews_df = db.get_reviews_df()

print(f"Loaded {len(apps_df)} apps and {len(reviews_df)} reviews")

# 1. Rating Distribution
fig, ax = plt.subplots(figsize=(9, 5))
scores = apps_df['score'].dropna()
n, bins, patches = ax.hist(scores, bins=20, color=COLORS['secondary'], edgecolor='white', alpha=0.9)
ax.axvline(scores.mean(), color=COLORS['danger'], linestyle='--', linewidth=2.5, label=f'Mean: {scores.mean():.2f}')
ax.axvline(scores.median(), color=COLORS['success'], linestyle='--', linewidth=2.5, label=f'Median: {scores.median():.2f}')
ax.set_xlabel('App Rating')
ax.set_ylabel('Number of Apps')
ax.set_title('Distribution of App Ratings')
ax.legend(frameon=True, facecolor='white', edgecolor=COLORS['light'])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(output_dir / 'rating_distribution.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: rating_distribution.png")

# 2. Genre Distribution
fig, ax = plt.subplots(figsize=(10, 6))
genre_counts = apps_df['genre'].value_counts().head(10)
colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(genre_counts)))[::-1]
bars = ax.barh(genre_counts.index[::-1], genre_counts.values[::-1], color=colors, edgecolor='white', height=0.7)
ax.set_xlabel('Number of Apps')
ax.set_title('Top 10 App Categories')
for bar in bars:
    width = bar.get_width()
    ax.text(width + 1, bar.get_y() + bar.get_height()/2, f'{int(width)}',
            va='center', fontsize=10, color=COLORS['primary'])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_xlim(0, genre_counts.max() * 1.15)
plt.tight_layout()
plt.savefig(output_dir / 'genre_distribution.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: genre_distribution.png")

# 3. Rating vs Installs
fig, ax = plt.subplots(figsize=(9, 5))
sample = apps_df.dropna(subset=['score', 'real_installs']).copy()
sample = sample[sample['real_installs'] > 0]
scatter = ax.scatter(sample['real_installs'], sample['score'],
                     alpha=0.6, c=COLORS['secondary'], s=60, edgecolor='white', linewidth=0.5)
ax.set_xscale('log')
ax.set_xlabel('Number of Installs (log scale)')
ax.set_ylabel('App Rating')
ax.set_title('Rating vs Install Count')

# Add correlation annotation
corr, p = stats.spearmanr(sample['score'], sample['real_installs'])
ax.annotate(f'Correlation: {corr:.2f}', xy=(0.05, 0.95), xycoords='axes fraction',
            fontsize=11, color=COLORS['primary'],
            bbox=dict(boxstyle='round', facecolor='white', edgecolor=COLORS['light']))

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(output_dir / 'rating_vs_installs.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: rating_vs_installs.png")

# 4. Review Distribution
fig, ax = plt.subplots(figsize=(8, 5))
rating_counts = reviews_df['score'].value_counts().sort_index()
bars = ax.bar(rating_counts.index, rating_counts.values, color=RATING_COLORS, edgecolor='white', width=0.7)
ax.set_xlabel('Star Rating')
ax.set_ylabel('Number of Reviews')
ax.set_title('Distribution of Review Ratings')
ax.set_xticks([1, 2, 3, 4, 5])
total = rating_counts.sum()
for bar, count in zip(bars, rating_counts.values):
    pct = count / total * 100
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + total*0.01,
            f'{pct:.0f}%', ha='center', va='bottom', fontsize=10, fontweight='bold', color=COLORS['primary'])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(output_dir / 'review_distribution.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: review_distribution.png")

# 5. Sentiment by Rating
from src.sentiment import SentimentAnalyzer
analyzer = SentimentAnalyzer()
reviews_sample = reviews_df.head(2000).copy()
reviews_with_sentiment = analyzer.batch_analyze(reviews_sample)

fig, ax = plt.subplots(figsize=(8, 5))
sentiment_by_rating = reviews_with_sentiment.groupby('score')['polarity'].mean()
bars = ax.bar(sentiment_by_rating.index, sentiment_by_rating.values, color=RATING_COLORS, edgecolor='white', width=0.7)
ax.axhline(0, color=COLORS['gray'], linestyle='-', linewidth=1)
ax.set_xlabel('Star Rating')
ax.set_ylabel('Average Sentiment Score')
ax.set_title('Sentiment Polarity by Star Rating')
ax.set_xticks([1, 2, 3, 4, 5])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(output_dir / 'sentiment_by_rating.png', dpi=150, bbox_inches='tight', facecolor='white')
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

from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)

fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'],
            annot_kws={'size': 14, 'weight': 'bold'},
            cbar_kws={'shrink': 0.8})
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual', fontsize=12)
ax.set_title(f'Sentiment Classification\nAccuracy: {accuracy:.1%}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'confusion_matrix.png', dpi=150, bbox_inches='tight', facecolor='white')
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
cluster_colors = {}
color_options = [COLORS['secondary'], COLORS['success'], COLORS['accent']]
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
    cluster_colors[c] = color_options[c]

cluster_df['strategy'] = cluster_df['cluster'].map(cluster_names)

fig, ax = plt.subplots(figsize=(9, 5))
for c in range(3):
    mask = cluster_df['cluster'] == c
    ax.scatter(cluster_df.loc[mask, 'log_installs'], cluster_df.loc[mask, 'score'],
               label=cluster_names[c], alpha=0.7, c=cluster_colors[c], s=60, edgecolor='white', linewidth=0.5)
ax.set_xlabel('Installs (log scale)')
ax.set_ylabel('App Rating')
ax.set_title('App Market Segments by Monetization Strategy')
ax.legend(frameon=True, facecolor='white', edgecolor=COLORS['light'], loc='lower right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(output_dir / 'clusters.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: clusters.png")

# 8. Correlation Heatmap
fig, ax = plt.subplots(figsize=(8, 6))
numeric_cols = ['score', 'ratings', 'reviews_count', 'real_installs', 'screenshot_count']
corr_matrix = apps_df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='Blues', center=0, fmt='.2f',
            ax=ax, square=True, linewidths=0.5,
            cbar_kws={'shrink': 0.8})
ax.set_title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig(output_dir / 'correlation_heatmap.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: correlation_heatmap.png")

print("\nAll figures generated with professional styling!")
