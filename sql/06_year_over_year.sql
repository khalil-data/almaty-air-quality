-- Heating-season mean by season (October of year N to April of N+1), and the change
-- against the season before.
WITH seasons AS (
    SELECT
        CASE WHEN CAST(strftime('%m', date) AS INTEGER) >= 10
             THEN CAST(substr(date, 1, 4) AS INTEGER)
             ELSE CAST(substr(date, 1, 4) AS INTEGER) - 1 END AS season_start,
        pm25
    FROM daily
    WHERE complete = 1
      AND location_id = (SELECT location_id FROM stations WHERE is_reference = 1)
      AND (CAST(strftime('%m%d', date) AS INTEGER) >= 1015
           OR CAST(strftime('%m%d', date) AS INTEGER) <= 415)
),
by_season AS (
    SELECT season_start, count(*) AS complete_days, avg(pm25) AS mean_pm25
    FROM seasons
    GROUP BY season_start
)
SELECT
    season_start || '-' || (season_start + 1)                         AS season,
    complete_days,
    round(mean_pm25, 1)                                               AS mean_pm25,
    round(mean_pm25 - LAG(mean_pm25) OVER (ORDER BY season_start), 1) AS change_vs_prior
FROM by_season
ORDER BY season_start;
