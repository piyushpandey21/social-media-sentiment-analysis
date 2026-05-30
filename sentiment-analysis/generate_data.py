"""
generate_data.py
Generates a realistic synthetic social media dataset (50,000+ records)
simulating tweets and Reddit posts about a brand (TechNova).

Includes business events that affect sentiment.
Run this first.
"""

import pandas as pd
import numpy as np
import os
import random

np.random.seed(42)
random.seed(42)

os.makedirs("data", exist_ok=True)
os.makedirs("outputs/charts", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)
os.makedirs("sql", exist_ok=True)

BRAND = "TechNova"

POSITIVE_TEMPLATES = [
    f"Really loving the new {BRAND} update! So smooth and fast.",
    f"{BRAND} just keeps getting better. Best product I've used.",
    f"Impressed with {BRAND} customer support, resolved my issue instantly!",
    f"The new {BRAND} feature is exactly what I needed. Great job!",
    f"Just switched to {BRAND} and I'm not going back. Amazing experience.",
    f"{BRAND} product quality is unmatched in this price range.",
    f"5 stars for {BRAND}. Delivery was fast and product is flawless.",
    f"Can't believe how good {BRAND}'s new model is. Total game changer.",
    f"Shoutout to {BRAND} for the amazing Black Friday deals!",
    f"Using {BRAND} for 2 years now, zero issues. Highly recommend.",
    f"Great experience with {BRAND} today. Happy customer here!",
    f"{BRAND} nailed it with this launch. Pre-ordered immediately.",
]

NEGATIVE_TEMPLATES = [
    f"{BRAND} app crashed AGAIN. This is getting ridiculous.",
    f"Terrible customer service from {BRAND}. Waited 3 days for a response.",
    f"My {BRAND} product stopped working after 2 months. Never buying again.",
    f"{BRAND} quality has gone downhill. Very disappointed.",
    f"Still waiting for my {BRAND} refund after 2 weeks. Unacceptable.",
    f"The new {BRAND} update broke everything. Please fix this ASAP.",
    f"Overpriced and underwhelming. {BRAND} used to be good.",
    f"Data privacy issues with {BRAND}? This is very concerning.",
    f"{BRAND} charged me twice and won't respond. DO NOT BUY.",
    f"Worst purchase ever. {BRAND} doesn't care about its customers.",
    f"Complete disappointment with {BRAND}'s latest release.",
    f"Why is {BRAND} so bad at handling complaints? Pathetic support.",
]

NEUTRAL_TEMPLATES = [
    f"Just bought a {BRAND} product. Will review after using it for a week.",
    f"Has anyone else tried the new {BRAND}? Curious about your thoughts.",
    f"{BRAND} announced their Q3 earnings today.",
    f"Wondering if {BRAND} will release a new version this year.",
    f"Comparison: {BRAND} vs competitors — what do you think?",
    f"{BRAND} is trending on Twitter today.",
    f"Got my {BRAND} package. Unboxing later.",
    f"Does anyone know {BRAND}'s return policy?",
    f"Saw a {BRAND} ad today. Interesting marketing angle.",
    f"Reading reviews before buying {BRAND}. Mixed opinions.",
    f"{BRAND} stock is up today apparently.",
    f"Is {BRAND} available in India? Asking for a friend.",
]

# Business events that shift sentiment
EVENTS = {
    "2023-01-15": ("Product Launch", "positive"),
    "2023-03-10": ("App Crash Bug",  "negative"),
    "2023-05-20": ("Bug Fix Update", "positive"),
    "2023-07-04": ("Data Breach",    "negative"),
    "2023-08-01": ("Apology + Fix",  "positive"),
    "2023-10-25": ("Black Friday Campaign", "positive"),
    "2023-12-01": ("Pricing Controversy",   "negative"),
}

PLATFORMS = ["Twitter", "Reddit", "Twitter", "Twitter"]  # Twitter skewed

dates = pd.date_range("2023-01-01", "2023-12-31", periods=50000)

records = []
for i, date in enumerate(dates):
    date_str = str(date.date())

    # Determine base sentiment probabilities, adjusted around events
    pos, neg, neu = 0.45, 0.25, 0.30
    for ev_date, (ev_name, ev_dir) in EVENTS.items():
        days_diff = (date.date() - pd.Timestamp(ev_date).date()).days
        if 0 <= days_diff <= 14:
            if ev_dir == "positive":
                pos += 0.20; neg -= 0.10
            else:
                neg += 0.25; pos -= 0.15
            break

    pos = max(0.05, min(pos, 0.90))
    neg = max(0.05, min(neg, 0.90))
    neu = max(0.10, 1 - pos - neg)

    sentiment_label = np.random.choice(
        ["positive", "negative", "neutral"],
        p=[pos / (pos+neg+neu), neg / (pos+neg+neu), neu / (pos+neg+neu)]
    )

    if sentiment_label == "positive":
        text = random.choice(POSITIVE_TEMPLATES)
        polarity = round(np.random.uniform(0.2, 1.0), 3)
    elif sentiment_label == "negative":
        text = random.choice(NEGATIVE_TEMPLATES)
        polarity = round(np.random.uniform(-1.0, -0.2), 3)
    else:
        text = random.choice(NEUTRAL_TEMPLATES)
        polarity = round(np.random.uniform(-0.15, 0.15), 3)

    records.append({
        "post_id":        f"POST-{i+1:06d}",
        "date":           date.date(),
        "platform":       random.choice(PLATFORMS),
        "text":           text,
        "sentiment_label": sentiment_label,
        "polarity_score": polarity,
        "likes":          int(np.random.exponential(20)),
        "shares":         int(np.random.exponential(5)),
        "topic":          np.random.choice(["Product Quality", "Customer Support",
                                            "Pricing", "App/Software", "Delivery", "General"]),
    })

df = pd.DataFrame(records)
df.to_csv("data/social_media_data.csv", index=False)
print(f"✅ Generated {len(df):,} records → data/social_media_data.csv")
print(f"   Sentiment distribution:\n{df['sentiment_label'].value_counts()}")
