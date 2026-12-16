-- Raw gap between heating and non-heating days. No weather controls: the regression
-- in airq.analysis does that part.
SELECT
    CASE WHEN CAST(strftime('%m%d', d.date) AS INTEGER) >= 1015
           OR CAST(strftime('%m%d', d.date) AS INTEGER) <= 415
         THEN 'heating' ELSE 'non-heating' END AS period,
    count(*)                    AS complete_days,
    round(avg(d.pm25), 1)       AS mean_pm25,
    round(avg(w.temp_c), 1)     AS mean_temp_c,
    round(avg(w.wind_ms), 2)    AS mean_wind_ms
FROM daily AS d
LEFT JOIN weather_daily AS w ON w.date = d.date
WHERE d.complete = 1
  AND d.location_id = (SELECT location_id FROM stations WHERE is_reference = 1)
GROUP BY period;
