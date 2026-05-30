"""
analysis.py
Social Media Sentiment & Trend Analysis
-----------------------------------------
NLP pipeline + SQL analysis + visualisation for 50K+ social media records.

Usage:
    python generate_data.py
    python analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import sqlite3
import os
import re
import warnings
from collections import Counter
warnings.filterwarnings("ignore")

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from textblob import TextBlob

# Download required NLTK data
for pkg in ["vader_lexicon", "stopwords", "punkt", "punkt_tab"]:
    nltk.download(pkg, quiet=True)

from nltk.sentiment.vader import SentimentIntensityAnalyzer

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 150, "font.family": "DejaVu Sans"})

POS_COLOR = "#2ECC71"
NEG_COLOR = "#E74C3C"
NEU_COLOR = "#95A5A6"
BRAND_COLOR = "#2E86AB"

os.makedirs("outputs/charts", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

# ── Load Data ─────────────────────────────────────────────────
print("📂 Loading data...")
df = pd.read_csv("data/social_media_data.csv", parse_dates=["date"])
print(f"   {len(df):,} records loaded | {df['date'].min().date()} → {df['date'].max().date()}")

# ── NLP Pipeline ─────────────────────────────────────────────
print("\n🔤 Running NLP pipeline...")
STOP_WORDS = set(stopwords.words("english")) | {"technova", "just", "got", "get", "s", "t"}

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()

def tokenize_and_filter(text):
    tokens = word_tokenize(clean_text(text))
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 2]

# TextBlob sentiment re-validation
def textblob_sentiment(text):
    tb = TextBlob(text)
    score = tb.sentiment.polarity
    if score > 0.1:   return "positive"
    elif score < -0.1: return "negative"
    else:              return "neutral"

# VADER sentiment
sia = SentimentIntensityAnalyzer()
def vader_sentiment(text):
    score = sia.polarity_scores(text)["compound"]
    if score >= 0.05:  return "positive"
    elif score <= -0.05: return "negative"
    else:               return "neutral"

print("   Applying TextBlob sentiment scoring...")
df["textblob_label"]  = df["text"].apply(textblob_sentiment)
print("   Applying VADER sentiment scoring...")
df["vader_label"]     = df["text"].apply(vader_sentiment)
df["tokens"]          = df["text"].apply(tokenize_and_filter)
df["word_count"]      = df["tokens"].apply(len)

# Agreement score between labels
df["models_agree"] = df["textblob_label"] == df["vader_label"]
agreement_pct = df["models_agree"].mean() * 100
print(f"   TextBlob vs VADER agreement: {agreement_pct:.1f}%")

# ── SQL Analysis ─────────────────────────────────────────────
print("\n🗄️  Loading into SQLite...")
conn = sqlite3.connect("outputs/sentiment.db")
df.drop(columns=["tokens"]).to_sql("posts", conn, if_exists="replace", index=False)

def run_query(sql, label=""):
    result = pd.read_sql_query(sql, conn)
    if label:
        print(f"\n{'─'*50}\n📊 {label}\n{'─'*50}")
        print(result.to_string(index=False))
    return result

overall = run_query("""
    SELECT sentiment_label, COUNT(*) AS post_count,
           ROUND(COUNT(*)*100.0/SUM(COUNT(*)) OVER(), 1) AS percentage,
           ROUND(AVG(polarity_score), 3) AS avg_polarity
    FROM posts GROUP BY sentiment_label ORDER BY post_count DESC
""", "Overall Sentiment Distribution")

monthly_trend = run_query("""
    SELECT strftime('%Y-%m', date) AS month,
           SUM(CASE WHEN sentiment_label='positive' THEN 1 ELSE 0 END) AS positive,
           SUM(CASE WHEN sentiment_label='negative' THEN 1 ELSE 0 END) AS negative,
           SUM(CASE WHEN sentiment_label='neutral'  THEN 1 ELSE 0 END) AS neutral,
           ROUND(AVG(polarity_score), 3) AS avg_polarity,
           COUNT(*) AS total_posts
    FROM posts GROUP BY month ORDER BY month
""", "Monthly Sentiment Trend")

platform_df = run_query("""
    SELECT platform, sentiment_label, COUNT(*) AS posts,
           ROUND(AVG(polarity_score),3) AS avg_polarity,
           SUM(likes) AS total_likes
    FROM posts GROUP BY platform, sentiment_label ORDER BY platform, posts DESC
""", "Platform Breakdown")

topic_df = run_query("""
    SELECT topic,
           ROUND(SUM(CASE WHEN sentiment_label='negative' THEN 1 ELSE 0 END)*100.0/COUNT(*),1) AS negative_pct,
           ROUND(AVG(polarity_score),3) AS avg_polarity,
           COUNT(*) AS posts
    FROM posts GROUP BY topic ORDER BY negative_pct DESC
""", "Topic Negativity Analysis")

# ── Business Events ───────────────────────────────────────────
EVENTS = {
    "2023-01-15": "Product Launch",
    "2023-03-10": "App Crash Bug",
    "2023-05-20": "Bug Fix Update",
    "2023-07-04": "Data Breach",
    "2023-08-01": "Apology + Fix",
    "2023-10-25": "Black Friday Campaign",
    "2023-12-01": "Pricing Controversy",
}

# ── CHART 1: Sentiment Distribution Pie ──────────────────────
print("\n📈 Generating charts...")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
colors = [POS_COLOR, NEG_COLOR, NEU_COLOR]
axes[0].pie(overall["post_count"], labels=overall["sentiment_label"],
            autopct="%1.1f%%", colors=colors, startangle=140,
            wedgeprops={"edgecolor":"white","linewidth":1.5})
axes[0].set_title("Overall Sentiment Distribution", fontweight="bold")

axes[1].bar(overall["sentiment_label"], overall["avg_polarity"],
            color=colors)
axes[1].set_ylabel("Average Polarity Score")
axes[1].set_title("Average Polarity by Sentiment", fontweight="bold")
axes[1].axhline(0, color="gray", linewidth=0.8, linestyle="--")
plt.suptitle("TechNova — 50K Post Sentiment Overview", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/charts/01_sentiment_distribution.png"); plt.close()

# ── CHART 2: Monthly Sentiment Trend (stacked area) ──────────
monthly_trend["month"] = pd.to_datetime(monthly_trend["month"])
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
ax1.stackplot(monthly_trend["month"],
              monthly_trend["positive"], monthly_trend["neutral"], monthly_trend["negative"],
              labels=["Positive", "Neutral", "Negative"],
              colors=[POS_COLOR, NEU_COLOR, NEG_COLOR], alpha=0.7)
ax1.set_ylabel("Post Count"); ax1.legend(loc="upper left")
ax1.set_title("Monthly Sentiment Volume (Stacked)", fontweight="bold")

ax2.plot(monthly_trend["month"], monthly_trend["avg_polarity"],
         color=BRAND_COLOR, linewidth=2, marker="o", markersize=4)
ax2.axhline(0, color="gray", linewidth=0.8, linestyle="--")
ax2.set_ylabel("Avg Polarity Score")
ax2.set_title("Monthly Average Polarity Score", fontweight="bold")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

for ev_date, ev_name in EVENTS.items():
    ev_dt = pd.Timestamp(ev_date)
    for ax in [ax1, ax2]:
        ax.axvline(ev_dt, color="orange", linewidth=1, linestyle=":", alpha=0.8)
    ax2.annotate(ev_name, xy=(ev_dt, ax2.get_ylim()[0]),
                 xytext=(5, 10), textcoords="offset points",
                 fontsize=7, color="darkorange", rotation=45)

plt.suptitle("TechNova Sentiment Timeline 2023", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/charts/02_monthly_sentiment_trend.png"); plt.close()

# ── CHART 3: Platform Comparison ─────────────────────────────
platform_pivot = platform_df.pivot(index="platform", columns="sentiment_label", values="posts").fillna(0)
platform_pivot.plot(kind="bar", figsize=(9, 5), color=[NEG_COLOR, POS_COLOR, NEU_COLOR],
                    width=0.6)
plt.title("Sentiment by Platform", fontsize=13, fontweight="bold")
plt.ylabel("Post Count"); plt.xlabel("")
plt.xticks(rotation=0); plt.legend(title="Sentiment")
plt.tight_layout()
plt.savefig("outputs/charts/03_platform_sentiment.png"); plt.close()

# ── CHART 4: Topic Negativity Bar ────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(topic_df["topic"], topic_df["negative_pct"], color=NEG_COLOR, alpha=0.8)
ax.bar_label(bars, fmt="%.1f%%", padding=3)
ax.set_xlabel("Negative Post %")
ax.set_title("Negativity Rate by Topic — Crisis Drivers", fontsize=13, fontweight="bold")
ax.axvline(topic_df["negative_pct"].mean(), color="gray", linestyle="--", label="Average")
ax.legend(); ax.invert_yaxis(); plt.tight_layout()
plt.savefig("outputs/charts/04_topic_negativity.png"); plt.close()

# ── CHART 5: Word Frequency (Positive vs Negative) ───────────
pos_words = Counter([w for tokens in df[df["sentiment_label"]=="positive"]["tokens"] for w in tokens])
neg_words = Counter([w for tokens in df[df["sentiment_label"]=="negative"]["tokens"] for w in tokens])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, counter, color, title in [
    (axes[0], pos_words, POS_COLOR, "Top Words — Positive Posts"),
    (axes[1], neg_words, NEG_COLOR, "Top Words — Negative Posts"),
]:
    top = pd.DataFrame(counter.most_common(15), columns=["word","count"])
    ax.barh(top["word"], top["count"], color=color, alpha=0.85)
    ax.invert_yaxis(); ax.set_title(title, fontweight="bold"); ax.set_xlabel("Frequency")
plt.suptitle("Keyword Frequency Analysis", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/charts/05_word_frequency.png"); plt.close()

# ── CHART 6: Polarity Score Distribution ─────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
for label, color in [("positive", POS_COLOR), ("negative", NEG_COLOR), ("neutral", NEU_COLOR)]:
    subset = df[df["sentiment_label"]==label]["polarity_score"]
    ax.hist(subset, bins=40, alpha=0.6, label=label.capitalize(), color=color)
ax.set_xlabel("Polarity Score (-1 to +1)")
ax.set_ylabel("Frequency")
ax.set_title("Polarity Score Distribution by Sentiment Class", fontsize=13, fontweight="bold")
ax.legend(); plt.tight_layout()
plt.savefig("outputs/charts/06_polarity_distribution.png"); plt.close()

# ── CHART 7: Engagement (Likes) by Sentiment ─────────────────
fig, ax = plt.subplots(figsize=(9, 5))
engagement = df.groupby("sentiment_label")[["likes","shares"]].mean().round(1)
engagement.plot(kind="bar", ax=ax, color=[BRAND_COLOR, "#F18F01"], width=0.6)
ax.set_title("Average Engagement (Likes & Shares) by Sentiment", fontsize=13, fontweight="bold")
ax.set_ylabel("Average Count"); ax.set_xlabel("")
ax.tick_params(axis="x", rotation=0); ax.legend()
plt.tight_layout()
plt.savefig("outputs/charts/07_engagement_by_sentiment.png"); plt.close()

# ── CHART 8: Business Event Impact — 7-day window polarity ───
daily_polarity = df.groupby("date")["polarity_score"].mean().reset_index()
daily_polarity["date"] = pd.to_datetime(daily_polarity["date"])
daily_polarity = daily_polarity.set_index("date").resample("W").mean().reset_index()

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(daily_polarity["date"], daily_polarity["polarity_score"],
        color=BRAND_COLOR, linewidth=1.8)
ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
ax.fill_between(daily_polarity["date"], daily_polarity["polarity_score"], 0,
                where=daily_polarity["polarity_score"]>0, alpha=0.2, color=POS_COLOR)
ax.fill_between(daily_polarity["date"], daily_polarity["polarity_score"], 0,
                where=daily_polarity["polarity_score"]<0, alpha=0.2, color=NEG_COLOR)
for ev_date, ev_name in EVENTS.items():
    ev_dt = pd.Timestamp(ev_date)
    ax.axvline(ev_dt, color="orange", linewidth=1.2, linestyle=":")
    ax.text(ev_dt, ax.get_ylim()[1]*0.85, ev_name,
            fontsize=7.5, rotation=40, color="darkorange", ha="left")
ax.set_title("Weekly Polarity Score vs Business Events — 2023", fontsize=13, fontweight="bold")
ax.set_xlabel("Week"); ax.set_ylabel("Avg Polarity")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
plt.tight_layout()
plt.savefig("outputs/charts/08_event_impact.png"); plt.close()

# ── Excel Report ──────────────────────────────────────────────
print("\n📄 Generating Excel report...")
with pd.ExcelWriter("outputs/reports/sentiment_analysis_report.xlsx", engine="openpyxl") as writer:
    df[["post_id","date","platform","text","sentiment_label","polarity_score",
        "textblob_label","vader_label","likes","shares","topic"]].head(1000)\
        .to_excel(writer, sheet_name="Sample Data (1K)", index=False)
    overall.to_excel(writer, sheet_name="Overall Sentiment", index=False)
    monthly_trend.to_excel(writer, sheet_name="Monthly Trend", index=False)
    platform_df.to_excel(writer, sheet_name="Platform Breakdown", index=False)
    topic_df.to_excel(writer, sheet_name="Topic Analysis", index=False)
    daily_polarity.to_excel(writer, sheet_name="Weekly Polarity", index=False)

conn.close()
print("\n✅ Analysis complete!")
print("   📊 Charts  → outputs/charts/  (8 charts)")
print("   📄 Report  → outputs/reports/sentiment_analysis_report.xlsx")
print("   🗄️  DB      → outputs/sentiment.db")
print(f"\n   Model Agreement (TextBlob vs VADER): {agreement_pct:.1f}%")
print("\n💡 Connect outputs/sentiment.db to Power BI for live sentiment dashboard.")
