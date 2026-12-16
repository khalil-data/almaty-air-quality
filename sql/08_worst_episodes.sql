-- Runs of consecutive complete days above 75 µg/m³ (gaps-and-islands). A missing or
-- cleaner day ends a run.
WITH bad AS (
    SELECT
        date,
        pm25,
        julianday(date) - ROW_NUMBER() OVER (ORDER BY date) AS island
    FROM daily
    WHERE complete = 1 AND pm25 > 75
      AND location_id = (SELECT location_id FROM stations WHERE is_reference = 1)
)
SELECT
    min(b.date)             AS start_date,
    max(b.date)             AS end_date,
    count(*)                AS days,
    round(avg(b.pm25), 1)   AS mean_pm25,
    round(max(b.pm25), 1)   AS peak_day_pm25,
    round(avg(w.temp_c), 1) AS mean_temp_c,
    round(avg(w.wind_ms), 2) AS mean_wind_ms
FROM bad AS b
LEFT JOIN weather_daily AS w ON w.date = b.date
GROUP BY b.island
ORDER BY peak_day_pm25 DESC, days DESC
LIMIT 10;
