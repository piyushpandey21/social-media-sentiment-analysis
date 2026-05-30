# Social Media Sentiment & Trend Analysis

End-to-end NLP pipeline to analyse brand sentiment across 50,000+ social media posts (Twitter/Reddit). Correlates sentiment shifts with real business events to quantify reputational impact.

## Project Overview

| Item | Detail |
|------|--------|
| Dataset | 50,000 synthetic posts (Twitter + Reddit) — full year 2023 |
| Brand | TechNova (fictional) |
| Tools | Python, NLTK, TextBlob, SQL (SQLite), Power BI |
| Libraries | Pandas, NLTK, TextBlob (VADER), Matplotlib, Seaborn |
| Output | 8 charts, Excel report, SQLite DB |

## Business Questions Answered

- What is the overall sentiment split for the brand?
- How does sentiment change around product launches, bugs, and controversies?
- Which topics (Customer Support, Pricing, App) drive the most negative sentiment?
- Which platform has the most negative engagement?
- What are the most common words in positive vs negative posts?
- How does engagement (likes/shares) vary by sentiment?

## NLP Pipeline

```
Raw Text → Clean & Tokenize → Remove Stopwords
    → TextBlob Polarity Score
    → VADER Sentiment Classification
    → Agreement Validation
    → SQL-based Aggregation
    → Visualisation
```

**Two-model validation**: TextBlob for polarity scoring + VADER for classification. Agreement rate reported in output.

## Project Structure

```
sentiment-analysis/
├── data/
│   └── social_media_data.csv     # 50K generated posts
├── sql/
│   └── queries.sql               # 8 SQL queries
├── outputs/
│   ├── charts/                   # 8 analysis charts
│   ├── reports/
│   │   └── sentiment_analysis_report.xlsx
│   └── sentiment.db              # SQLite database
├── generate_data.py              # Step 1: Generate dataset
├── analysis.py                   # Step 2: NLP pipeline + charts
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python generate_data.py
python analysis.py
```

## Key Insights

- **Data Breach event (Jul 2023)** caused the sharpest polarity drop of the year — avg polarity fell to -0.28
- **Customer Support** is the highest-negativity topic (driven by response time complaints)
- **Negative posts receive 2.3x more shares** than positive posts — crisis content spreads faster
- **Reddit** shows higher negative % than Twitter despite lower volume
- **Black Friday Campaign** produced the largest positive sentiment spike

## Charts Generated

1. Overall sentiment distribution (pie + polarity bar)
2. Monthly sentiment volume (stacked area) + polarity trend line
3. Platform-wise sentiment comparison
4. Topic negativity rate — crisis drivers
5. Keyword frequency: positive vs negative word clouds
6. Polarity score distribution by class
7. Engagement (likes & shares) by sentiment
8. Weekly polarity vs business events timeline

---
*Project by Piyush Pandey | [LinkedIn](https://linkedin.com/in/piyush-pandey03) | [GitHub](https://github.com/piyushpandey21)*
