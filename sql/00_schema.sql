-- Rebuilt from data/processed on every run, so dropping is safe.
DROP TABLE IF EXISTS stations;
DROP TABLE IF EXISTS hourly;
DROP TABLE IF EXISTS daily;
DROP TABLE IF EXISTS weather_daily;

CREATE TABLE stations (
    location_id  INTEGER PRIMARY KEY,
    name         TEXT,
    provider     TEXT,
    lat          REAL,
    lon          REAL,
    is_reference INTEGER NOT NULL
);

CREATE TABLE hourly (
    location_id INTEGER NOT NULL REFERENCES stations (location_id),
    time_utc    TEXT    NOT NULL,
    time_local  TEXT    NOT NULL,
    date        TEXT    NOT NULL,
    year        INTEGER NOT NULL,
    month       INTEGER NOT NULL,
    hour        INTEGER NOT NULL,
    weekday     INTEGER NOT NULL,   -- 0 = Monday
    pm25_raw    REAL,
    pm25        REAL,               -- NULL unless the hour passed every check
    flag        TEXT    NOT NULL,
    PRIMARY KEY (location_id, time_utc)
);

CREATE TABLE daily (
    location_id INTEGER NOT NULL REFERENCES stations (location_id),
    date        TEXT    NOT NULL,
    pm25        REAL,               -- NULL when fewer than 18 valid hours
    pm25_max    REAL,
    valid_hours INTEGER NOT NULL,
    complete    INTEGER NOT NULL,
    PRIMARY KEY (location_id, date)
);

CREATE TABLE weather_daily (
    date         TEXT PRIMARY KEY,
    temp_c       REAL,
    temp_min_c   REAL,
    rh_pct       REAL,
    wind_ms      REAL,
    pressure_hpa REAL,
    wind_dir_deg REAL
);

CREATE INDEX idx_hourly_date ON hourly (date);
CREATE INDEX idx_daily_date ON daily (date);
