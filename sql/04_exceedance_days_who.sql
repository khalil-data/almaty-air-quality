-- Days above the WHO 2021 24-hour guideline (15 µg/m³) and interim target 1 (75 µg/m³).
SELECT
    location_id,
    substr(date, 1, 4)                         AS year,
    count(*)                                   AS complete_days,
    sum(pm25 > 15)                             AS days_above_15,
    round(100.0 * sum(pm25 > 15) / count(*), 1) AS share_above_15_pct,
    sum(pm25 > 75)                             AS days_above_75,
    round(avg(pm25), 1)                        AS mean_pm25
FROM daily
WHERE complete = 1
GROUP BY location_id, substr(date, 1, 4)
ORDER BY location_id, year;
