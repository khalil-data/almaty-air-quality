-- Hours of the day at the reference monitor, ranked by mean PM2.5, split by heating season.
WITH tagged AS (
    SELECT
        hour,
        pm25,
        CASE WHEN CAST(strftime('%m%d', date) AS INTEGER) >= 1015
               OR CAST(strftime('%m%d', date) AS INTEGER) <= 415
             THEN 'heating' ELSE 'non-heating' END AS period
    FROM hourly
    WHERE pm25 IS NOT NULL
      AND location_id = (SELECT location_id FROM stations WHERE is_reference = 1)
)
SELECT
    period,
    hour,
    round(avg(pm25), 1) AS mean_pm25,
    RANK() OVER (PARTITION BY period ORDER BY avg(pm25) DESC) AS rank_in_period
FROM tagged
GROUP BY period, hour
ORDER BY period, rank_in_period;
