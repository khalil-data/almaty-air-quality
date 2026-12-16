-- Stations ranked by heating-season mean. Only days every station could have measured
-- would make this a fair race; with one station it is a single row.
SELECT
    s.location_id,
    s.name,
    s.provider,
    count(d.pm25)            AS complete_days,
    round(avg(d.pm25), 1)    AS mean_pm25,
    round(avg(CASE WHEN CAST(strftime('%m%d', d.date) AS INTEGER) >= 1015
                     OR CAST(strftime('%m%d', d.date) AS INTEGER) <= 415
                   THEN d.pm25 END), 1) AS heating_mean_pm25,
    DENSE_RANK() OVER (ORDER BY avg(d.pm25) DESC) AS rank
FROM stations AS s
JOIN daily AS d ON d.location_id = s.location_id AND d.complete = 1
GROUP BY s.location_id, s.name, s.provider
ORDER BY rank;
