# Play Store Market Intelligence

A data science toolkit for analyzing Google Play Store apps and reviews, designed to help indie developers make data-driven decisions.

## Overview

This project provides market intelligence by analyzing real Google Play Store data:

- **Data Collection**: Scrape app metadata and user reviews using `google-play-scraper`
- **Exploratory Analysis**: Understand market dynamics, rating distributions, and pricing patterns
- **Sentiment Analysis**: Extract insights from user reviews using NLP
- **Machine Learning**: Predict app success and segment the market
- **Interactive Dashboard**: Streamlit app for visualizing insights

## Project Structure

```
playstore-intelligence/
├── src/
│   ├── scraper.py          # Data collection from Play Store
│   ├── preprocessing.py    # Data cleaning and preparation
│   ├── features.py         # Feature engineering
│   ├── models.py           # ML models (Linear Regression, k-NN, k-Means)
│   └── sentiment.py        # Sentiment analysis
├── data/
│   ├── raw/                # Raw scraped data
│   └── processed/          # Cleaned datasets
├── dashboard/
│   └── app.py              # Streamlit dashboard
├── analysis/
│   └── eda.ipynb           # Exploratory data analysis notebook
├── reports/
│   └── figures/            # Generated visualizations
├── pyproject.toml          # Project dependencies
└── README.md
```

## Installation

### Prerequisites

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/playstore-intelligence.git
cd playstore-intelligence

# Create virtual environment and install dependencies with uv
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -e .

# Or with pip
python -m venv .venv
source .venv/bin/activate
pip install -e .

# Download NLTK data for sentiment analysis
python -c "import nltk; nltk.download('vader_lexicon')"
```

## Quick Start

### 1. Collect Data

```python
from src.scraper import PlayStoreScraper
from src.preprocessing import DataPreprocessor

# Initialize scraper
scraper = PlayStoreScraper()

# Collect apps and reviews (adjust numbers as needed)
apps_df, reviews_df = scraper.collect_all_categories(
    n_apps_per_category=50,
    reviews_per_app=200
)

# Clean and process the data
preprocessor = DataPreprocessor()
apps_clean, reviews_clean = preprocessor.process_and_save(apps_df, reviews_df)
```

### 2. Run Analysis

```python
from src.features import FeatureEngineer
from src.sentiment import SentimentAnalyzer
from src.models import AppModels

# Feature engineering
engineer = FeatureEngineer()
apps_featured = engineer.engineer_app_features(apps_clean, reviews_clean)

# Sentiment analysis
analyzer = SentimentAnalyzer()
insights = analyzer.generate_insights_report(reviews_clean)

# Train models
models = AppModels()
X, y, features = models.prepare_regression_data(apps_featured)
results = models.train_rating_predictor(X, y, features)
```

### 3. Launch Dashboard

```bash
streamlit run dashboard/app.py
```

## Features

### Data Collection

- Scrape app metadata: title, rating, installs, price, description, etc.
- Collect user reviews with pagination support
- Rate limiting to avoid IP blocks
- Support for multiple categories

### Machine Learning Models

| Model              | Purpose             | Target             |
| ------------------ | ------------------- | ------------------ |
| Linear Regression  | Predict app ratings | Rating (1-5)       |
| k-NN Classifier    | Predict app success | Success/Struggling |
| k-Means Clustering | Market segmentation | App clusters       |

### Sentiment Analysis

- Polarity scoring using TextBlob
- Keyword extraction from positive/negative reviews
- Feature request detection
- Complaint analysis

### Dashboard Pages

1. **Market Overview**: Category distributions, rating patterns, market size
2. **Competitor Analysis**: Compare apps side-by-side with radar charts
3. **Review Intelligence**: Sentiment trends, top complaints/praises
4. **Success Predictor**: Input app features, get success prediction

## Example Insights

```
MARKET INSIGHTS:
• Average app rating across categories: 4.1
• 78% of apps are free
• Apps updated within 30 days have 0.3 higher ratings on average

TOP USER COMPLAINTS:
• "crashes" - mentioned in 12% of 1-star reviews
• "ads" - mentioned in 8% of negative reviews
• "slow" - common performance complaint

FEATURE REQUESTS:
• Dark mode
• Offline support
• Widget functionality
```

## Technologies

- **Python 3.10+**
- **Data**: pandas, numpy
- **ML**: scikit-learn
- **NLP**: TextBlob, NLTK
- **Visualization**: matplotlib, seaborn, plotly
- **Dashboard**: Streamlit
- **Scraping**: google-play-scraper

## Course Coverage

This project covers all major DS-301 topics:

- Exploratory Data Analysis
- Statistical Inference & Hypothesis Testing
- Linear Regression
- k-NN Classification
- k-Means Clustering
- Feature Engineering
- Data Visualization
- Ethics in Data Science

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- [google-play-scraper](https://github.com/JoMingyu/google-play-scraper) for data collection
- DS-301 Introduction to Data Science course
