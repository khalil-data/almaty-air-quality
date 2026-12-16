-- Mean PM2.5 per station per calendar month, with how many hours back each mean.
SELECT
    location_id,
    substr(date, 1, 7)      AS month,
    round(avg(pm25), 1)     AS mean_pm25,
    count(pm25)             AS valid_hours,
    count(*)                AS hours
FROM hourly
GROUP BY location_id, substr(date, 1, 7)
ORDER BY location_id, month;
