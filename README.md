# Google Play Store Market Intelligence

A data science project analyzing Google Play Store apps and reviews to help indie developers make data-driven decisions.

## Dataset

- **282 apps** across 26 genres
- **9,170 user reviews**
- Stored in SQLite database (`data/playstore.db`)

## Project Structure

```
├── src/
│   ├── database.py        # SQLite database operations
│   ├── scraper.py         # Data collection from Play Store
│   └── sentiment.py       # Sentiment analysis with TextBlob
├── data/
│   └── playstore.db       # SQLite database
├── analysis/
│   ├── eda.ipynb          # Exploratory data analysis notebook
│   └── figures/           # Generated visualizations
├── presentation.qmd       # Quarto presentation source
├── presentation.pptx      # Generated PowerPoint
├── reference.pptx         # PowerPoint template for styling
├── generate_figures.py    # Script to generate figures
└── pyproject.toml         # Project dependencies
```

## Key Findings

1. **Ratings drive downloads** - Strong positive correlation (r=0.35, p<0.05)
2. **Reviews are polarized** - Users either love (5★) or hate (1★) apps
3. **Ads hurt ratings** - Apps with ads have statistically lower ratings
4. **Visuals matter** - More screenshots and videos increase downloads

## Machine Learning

| Algorithm | Task | Result |
|-----------|------|--------|
| Naive Bayes | Sentiment Classification | 85% accuracy |
| Linear Regression | Download Prediction | Rating is strongest predictor |
| k-Means | Market Segmentation | 3 monetization strategies identified |

## Installation

```bash
# Create virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -e .
```

## Usage

### Run Analysis Notebook

```bash
jupyter lab analysis/eda.ipynb
```

### Generate Presentation Figures

```bash
python generate_figures.py
```

### Build Presentation

```bash
quarto render presentation.qmd
```

### Customize Presentation Style

1. Open `reference.pptx` in PowerPoint
2. Edit slide masters (View → Slide Master)
3. Save and re-run `quarto render presentation.qmd`

## Presentation Sections

The presentation is divided into 5 sections for easy group collaboration:

| Section | Slides | Content |
|---------|--------|---------|
| Introduction | 2 | Challenge, Approach |
| Exploratory Data Analysis | 4 | Genre, Ratings, Downloads, Reviews |
| Statistical Analysis | 2 | Sentiment validation, Hypothesis tests |
| Machine Learning | 3 | Classification, Regression, Clustering |
| Conclusions | 4 | Insights, Recommendations, Limitations |

## Technologies

- **Python 3.10+**
- **Data**: pandas, SQLite
- **ML**: scikit-learn
- **NLP**: TextBlob
- **Visualization**: matplotlib, seaborn
- **Presentation**: Quarto
- **Scraping**: google-play-scraper

## Course Coverage

This project covers DS-301 topics:

- Exploratory Data Analysis
- Statistical Inference & Hypothesis Testing
- Linear Regression
- Naive Bayes Classification
- k-Means Clustering
- Feature Engineering
- Data Visualization

## License

MIT License
