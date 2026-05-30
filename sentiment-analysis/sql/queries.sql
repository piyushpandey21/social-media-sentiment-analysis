-- ============================================================
-- Social Media Sentiment Analysis — SQL Queries
-- Database: SQLite (sentiment.db)  |  Table: posts
-- ============================================================

-- 1. Overall Sentiment Distribution
SELECT
    sentiment_label,
    COUNT(*)                           AS post_count,
    ROUND(COUNT(*)*100.0/SUM(COUNT(*)) OVER(), 1) AS percentage
FROM posts
GROUP BY sentiment_label
ORDER BY post_count DESC;

-- 2. Monthly Sentiment Trend
SELECT
    strftime('%Y-%m', date)     AS month,
    sentiment_label,
    COUNT(*)                    AS post_count,
    ROUND(AVG(polarity_score), 3) AS avg_polarity
FROM posts
GROUP BY month, sentiment_label
ORDER BY month, sentiment_label;

-- 3. Platform-wise Sentiment Breakdown
SELECT
    platform,
    sentiment_label,
    COUNT(*)                             AS posts,
    ROUND(AVG(polarity_score), 3)        AS avg_polarity,
    SUM(likes)                           AS total_likes,
    SUM(shares)                          AS total_shares
FROM posts
GROUP BY platform, sentiment_label
ORDER BY platform, posts DESC;

-- 4. Topic-wise Sentiment (what topics drive negativity?)
SELECT
    topic,
    COUNT(*)                                          AS total_posts,
    SUM(CASE WHEN sentiment_label='negative' THEN 1 ELSE 0 END) AS negative_posts,
    ROUND(SUM(CASE WHEN sentiment_label='negative' THEN 1 ELSE 0 END)*100.0/COUNT(*), 1) AS negative_pct,
    ROUND(AVG(polarity_score), 3)                     AS avg_polarity
FROM posts
GROUP BY topic
ORDER BY negative_pct DESC;

-- 5. Most Engaging Negative Posts (crisis signals)
SELECT
    post_id, date, platform, topic,
    text,
    polarity_score,
    likes + shares AS total_engagement
FROM posts
WHERE sentiment_label = 'negative'
ORDER BY total_engagement DESC
LIMIT 10;

-- 6. Weekly Sentiment Score (rolling view with window)
SELECT
    strftime('%Y-%W', date)       AS week,
    ROUND(AVG(polarity_score), 3) AS avg_weekly_polarity,
    COUNT(*)                      AS total_posts,
    SUM(CASE WHEN sentiment_label='positive' THEN 1 ELSE 0 END) AS positive,
    SUM(CASE WHEN sentiment_label='negative' THEN 1 ELSE 0 END) AS negative
FROM posts
GROUP BY week
ORDER BY week;

-- 7. Sentiment Score Percentiles (CTE)
WITH ranked AS (
    SELECT
        polarity_score,
        NTILE(4) OVER (ORDER BY polarity_score) AS quartile
    FROM posts
)
SELECT
    quartile,
    ROUND(MIN(polarity_score), 3) AS min_score,
    ROUND(MAX(polarity_score), 3) AS max_score,
    COUNT(*) AS post_count
FROM ranked
GROUP BY quartile;

-- 8. Positive sentiment share per month (for trend dashboard)
SELECT
    strftime('%Y-%m', date) AS month,
    ROUND(
        SUM(CASE WHEN sentiment_label='positive' THEN 1 ELSE 0 END)*100.0/COUNT(*), 1
    ) AS positive_share_pct,
    ROUND(AVG(polarity_score), 3) AS avg_polarity
FROM posts
GROUP BY month
ORDER BY month;
