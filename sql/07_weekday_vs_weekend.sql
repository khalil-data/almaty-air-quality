-- Mean PM2.5 by day of week inside each period. Weather is not held constant here.
SELECT
    CASE WHEN CAST(strftime('%m%d', date) AS INTEGER) >= 1015
           OR CAST(strftime('%m%d', date) AS INTEGER) <= 415
         THEN 'heating' ELSE 'non-heating' END AS period,
    CAST(strftime('%w', date) AS INTEGER)   AS dow_sun0,
    CASE CAST(strftime('%w', date) AS INTEGER)
        WHEN 0 THEN 'Sun' WHEN 1 THEN 'Mon' WHEN 2 THEN 'Tue' WHEN 3 THEN 'Wed'
        WHEN 4 THEN 'Thu' WHEN 5 THEN 'Fri' ELSE 'Sat' END AS day,
    count(*)            AS complete_days,
    round(avg(pm25), 1) AS mean_pm25
FROM daily
WHERE complete = 1
  AND location_id = (SELECT location_id FROM stations WHERE is_reference = 1)
GROUP BY period, dow_sun0
ORDER BY period, dow_sun0;
