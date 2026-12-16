# Almaty Air Quality

With the weather held constant, Almaty's PM2.5 runs 45% higher in the heating season (95% CI: 32 to 60%). A gradient boosting model forecasts tomorrow's level with 11.8% less error than "tomorrow equals today". In winter 2025-26, 121 low-cost sensors show the smog sitting in the low, northern part of the city: the lower a sensor stands, the dirtier its air.

## The question

Where and when is Almaty's air worst? How much of the winter peak comes from the heating season rather than from cold, still weather? Can we forecast tomorrow's PM2.5 better than a naive guess?

A monthly chart shows that winter is bad. It cannot tell a city budget office whether money spent on heating would buy cleaner air, because winter is also when the air is coldest and calmest. I separate the two with a regression, then test whether a next-day forecast is good enough to act on.

## Data sources

| Source | What it gives | License |
|---|---|---|
| [OpenAQ](https://openaq.org), location [8876](https://explore.openaq.org/locations/8876), from the [OpenAQ AWS archive](https://registry.opendata.aws/openaq/) and the v3 API | Hourly PM2.5 from the reference-grade monitor reported through US EPA AirNow, 1 Sep 2020 to 14 Nov 2025 | AirNow data is a US government work in the public domain; credit OpenAQ as the distributor |
| OpenAQ, 148 AirGradient and 38 Clarity locations in the Almaty box | Hourly PM2.5 (and humidity for AirGradient) from low-cost sensors, Apr 2024 to Dec 2026 | Per provider terms on OpenAQ; credit OpenAQ and the network |
| [NOAA Integrated Surface Database](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database), station 36870 "Almaty", from the [NOAA Open Data copy on AWS](https://registry.opendata.aws/noaa-isd/) | Measured temperature, dew point, wind and pressure every three hours, 2.2 km from the monitor | Free for non-commercial use; non-US stations fall under WMO Resolution 40 limits on resale |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | Modelled hourly weather for the days ISD lacks | CC BY 4.0 |
| [NASA SRTM](https://registry.opendata.aws/terrain-tiles/) 1 arc-second, terrain tiles on AWS | Ground height at each sensor | Public domain |
| [Bureau of National Statistics of Kazakhstan](https://stat.gov.kz/en/open-data/pollution/482928/) | Official annual mean PM2.5 by city, as an optional benchmark | Official open data; cite the Bureau |

**Why the study ends on 14 November 2025.** Monitor 8876 is the only reference-grade PM2.5 monitor in the Almaty box on OpenAQ, and it went silent there after 14 November 2025. The API returned no rows from 15 November 2025 to 15 December 2026. Rather than fill that year with low-cost readings, the headline results stop on the monitor's last day, and the low-cost sensors get their own section below.

**Which days use modelled weather.** NOAA retired ISD after 24 August 2025, so measured weather stops there. Of the 1,901 days in the window, 1,765 use ISD and 136 use Open-Meteo: all 82 days from 25 August to 14 November 2025, plus 54 scattered days between 2020 and 2025 where the station sent fewer than six reports. `reports/metrics.json` lists every modelled date range. Open-Meteo's sea-level pressure is used, so both sources share one scale.

## Method

1. Download every daily archive file for monitor 8876, then ask the API for the days after the archive's last file.
2. Convert to Almaty local time. Kazakhstan moved from UTC+6 to UTC+5 on 1 March 2024; the time zone database handles the switch.
3. Put the monitor on a full hourly grid so gaps show up as rows. Flag values outside -5 to 1,000 µg/m³, single-hour spikes more than four times both neighbours, and eight or more identical non-zero hours in a row.
4. Count a day only when at least 18 of its 24 hours are valid.
5. Take weather from ISD where the station reported at least six times that day, and from Open-Meteo otherwise.
6. Load everything into SQLite and answer the descriptive questions in plain SQL (`sql/`).
7. Estimate the heating season effect with a log-linear regression and Newey-West standard errors.
8. Forecast next-day mean PM2.5 and score it with rolling-origin validation.

Every headline number, regression and forecast uses monitor 8876 alone. The low-cost sensors never enter them.

## Data audit

![Coverage by month](reports/figures/data_coverage.png)

| Year | Valid hours | Complete days | Days above 15 µg/m³ | Mean PM2.5 (µg/m³) |
|---|---|---|---|---|
| 2020 (from 1 Sep) | 77.4% | 84 | 68 | 50.7 |
| 2021 | 36.9% | 122 | 77 | 43.3 |
| 2022 | 38.9% | 146 | 127 | 38.7 |
| 2023 | 81.9% | 299 | 142 | 25.9 |
| 2024 | 94.7% | 344 | 157 | 24.1 |
| 2025 (to 14 Nov) | 99.3% | 315 | 164 | 25.6 |

Across the window, 70.1% of hours have a valid reading and 1,310 of 1,901 days are complete. The checks removed five hours, all single-hour spikes. The 2021 and 2022 gaps fall mostly in spring and summer, so those years' means lean toward winter and do not compare with 2023 to 2025. For a fair single-year figure I use 2024, the year with the most complete days.

## Findings

**1. January air carries seven times the PM2.5 of August air.** January averages 68.6 µg/m³ and August 10.1. In 2024, 157 of 344 measured days (46%) broke the WHO 24-hour guideline of 15 µg/m³, and the annual mean of 24.1 is 4.8 times the WHO annual guideline of 5. Over the full window, 120 days averaged above 75 µg/m³, the WHO's loosest interim target. The worst run was 24 to 29 December 2020, six days at a mean of 154 µg/m³; the ten worst are in `reports/tables/worst_episodes.csv`, and all fall between 9 December and 30 January.

![Monthly profile](reports/figures/monthly_profile.png)
![WHO exceedance by year](reports/figures/who_exceedance.png)

**2. The heating season adds about 45% on top of what the weather explains.** With no controls, heating-season days run 189% higher (95% CI: 154 to 228%). Adding temperature (with a squared term), wind, humidity, pressure, year and weekday cuts that to 45% (32 to 60%). Keeping only the 30 days either side of the 15 October and 15 April switch dates, where the weather on both sides is similar, gives 41% (27 to 57%). Two designs with different weak spots agree, which is why I trust the number.

![Heating season effect](reports/figures/heating_effect.png)

**3. Smog peaks in the early afternoon, and weekends bring no relief.** In the heating season the hourly mean climbs from 27.5 µg/m³ at 05:00 to 62.3 at 14:00. One monitor cannot say why; daytime valley winds that carry air across the city are one candidate. After weather controls, weekends come out 5% higher than weekdays, but the 95% interval runs from -1 to 10% (p = 0.08), so the difference is not significant. Commuter traffic does not look like the main winter driver.

![Hour by month heatmap](reports/figures/hour_month_heatmap.png)

## Forecast results

Next-day mean PM2.5, 555 test days from 12 April 2024 to 13 November 2025, six expanding-window folds. Each fold trains only on days before it.

| Model | MAE (µg/m³) | RMSE (µg/m³) | MAE vs persistence | Alert precision | Alert recall |
|---|---|---|---|---|---|
| Persistence (tomorrow = today) | 7.79 | 13.75 | baseline | 0.69 | 0.69 |
| Same weekday last week | 10.62 | 19.29 | -36.3% | 0.60 | 0.59 |
| Ridge regression | 6.96 | **11.67** | +10.6% | 0.76 | 0.76 |
| Gradient boosting | **6.87** | 11.94 | **+11.8%** | **0.79** | 0.76 |

An alert is a forecast of 35.5 µg/m³ or more, the EPA level where air turns unhealthy for sensitive groups. Features use only what is known by the end of today: recent PM2.5, today's weather and tomorrow's calendar.

Gradient boosting has the lowest MAE and the most precise alerts; ridge has the lowest RMSE, so it makes fewer large misses. The gap between them is small, 0.09 µg/m³ of MAE. Both beat persistence in five of six folds. In the November to February fold, when warnings matter most, gradient boosting is 20.5% better than persistence and ridge 15.7%. Each model loses one fold: gradient boosting by 1.8% from February to May 2025, ridge by 6.9% in summer 2025. Smog carries over from day to day, so persistence is a hard baseline and a gain of about 11% is real but modest. I left Prophet out; a next-day forecast lives on lags and weather, not on the long seasonal curves Prophet is built for.

![Forecast vs actual](reports/figures/forecast_vs_actual.png)

## Winter 2025-26 across the city

Monitor 8876 was silent for the whole of winter 2025-26. For that winter the only readings come from low-cost sensors, so everything in this section is **low-cost and indicative**, never equal to the reference monitor. Of the 148 AirGradient and 38 Clarity locations, 121 AirGradient sensors had at least 30 complete days between 1 December 2025 and 28 February 2026, 7,260 sensor-days in all. The Clarity sensors had all stopped by early December 2025.

**The ranking holds; the levels do not.** The order of sensors from dirtiest to cleanest is the same with or without the humidity correction (Spearman rho 1.00 between the two rankings), so the geography below does not depend on the correction. The levels do, so they are given as a range from EPA-corrected to raw:

- Median sensor winter mean: 37.4 to 67.5 µg/m³.
- Sensor-days above the WHO 24-hour guideline: 85.0% to 96.0%.

**Smog sits low and north.** Winter means rise toward the north of the box (Spearman rho 0.71 with latitude) and fall with ground height (rho -0.78), on corrected and raw readings alike. The northern third of sensors read 1.5 times the PM2.5 of the southern third, and the lowest third of sensors (below 751 m) read 1.5 times the highest third (above 845 m). Latitude and height move almost together here (rho -0.96), so I checked which one carries the pattern. With latitude held fixed, height still tracks the winter mean (partial rho -0.49); with height held fixed, latitude barely does (-0.21). **Height explains the gradient better than latitude.** That fits a cold-air pool trapped in the valley floor under winter inversions. Medeu, the clean outlier at 1,618 m, does not drive the result: without it, the height correlation is still -0.77.

| | Sensor | EPA-corrected | Raw | Height |
|---|---|---|---|---|
| Dirtiest | Almaty 2 t/zh vokzaly | 59.8 | 110.8 | 755 m |
| | №11 orta mektep | 54.1 | 100.1 | 682 m |
| | №170 mektep | 49.3 | 91.1 | 681 m |
| | №107 mektep | 49.3 | 90.6 | 725 m |
| | №184 mektep | 49.1 | 90.1 | 767 m |
| Cleanest | Medeu | 6.7 | 7.2 | 1,618 m |
| | №190 mektep | 17.7 | 28.9 | 1,192 m |
| | Ermensai (Juldyz – Ortalyq) | 18.0 | 30.1 | 1,131 m |
| | №47 mektep | 19.6 | 33.4 | 1,148 m |
| | №193 mektep | 19.7 | 33.9 | 670 m |

Winter means in µg/m³. Every sensor and its coordinates are in `tableau/sensors_winter.csv`.

![Winter map](reports/figures/sensors_winter_map.png)
![Winter mean by height](reports/figures/sensors_winter_gradient.png)

### How far the low-cost sensors are from the reference

Each sensor's daily means are compared with monitor 8876 on days both have a complete record.

**Humidity correction.** Optical sensors count swollen water droplets as particles, so humid air reads high. I applied the US EPA correction for Plantower sensors: PM2.5 = 0.524 × raw − 0.0862 × RH + 5.75 (Barkjohn, Gantt and Clements 2021, [Atmos. Meas. Tech. 14, 4617-4637](https://doi.org/10.5194/amt-14-4617-2021)). It uses the sensor's own humidity where it reports one (AirGradient), and the city reading otherwise (Clarity sends none). **It does not fit here.** The formula was fitted to PurpleAir sensors in the United States, and it pulls these sensors far below the monitor:

| Network | Sensors | Paired days | Sensor / reference, raw | Sensor / reference, EPA | Median daily r |
|---|---|---|---|---|---|
| Clarity, all | 33 | 8,935 | 1.12 | 0.62 | 0.71 |
| Clarity, within 5 km of 8876 | 6 | 1,733 | 1.08 | 0.59 | 0.84 |
| AirGradient | 1 | 331 | 1.45 | 0.84 | 0.94 |

**Clarity: a local calibration.** A straight line fitted to the Clarity sensors within 5 km of the monitor gives **reference = 6.52 + 0.700 × raw** (R² 0.65, 5 sensors, 1,655 paired days). One nearby sensor, Ritz Palace, was left out of the fit: its daily readings barely moved with the monitor (r 0.18), the mark of a failing sensor rather than a biased one. The line removes the slope error, but it does not cut the day-to-day error: the mean absolute error is 7.3 µg/m³ for raw readings and 7.3 after calibration, and 7.9 when each sensor is scored by a line fitted without it. Clarity sensors near the monitor already read close to it on average; what remains is scatter, which no single line can fix.

**AirGradient: one sensor only.** Only one AirGradient sensor, Qapparov köşesı (4.9 km away), overlapped the reference monitor, for 331 days. Raw, it read 1.45 times the monitor; EPA-corrected, 0.84 times. One sensor is too few to fit a calibration that the other 120 could borrow, so the winter section gives both versions instead of picking one.

**One extra quality rule for low-cost sensors.** Several Clarity sensors failed for months and read 1,000 to 3,700 µg/m³. The hourly checks drop those hours, but on the same days the sensor also reads 300 to 1,000, which passes every check. So for low-cost sensors only, a day with any impossible hour is dropped whole.

## What to do with this

- **Schools:** from December to February, move outdoor sport before 09:00 or indoors. At this monitor the heating-season afternoon runs more than twice the early-morning level. Schools on the low, northern side of the city need this most.
- **The city:** issue next-day warnings from the gradient boosting forecast. In the test period it caught 76% of days that reached 35.5 µg/m³, and 79% of its warnings were right; the "same as today" rule scored 69% on both. Put a second reference monitor in the north of the city, where the low-cost sensors read worst and where 8876 cannot see.
- **Delivery and outdoor businesses:** plan for most winter days being above the WHO guideline, not for a few bad ones. Budget masks, cab filters and shift timing for the whole season, and use the forecast for day-to-day calls.

## Limitations

- The headline results rest on one monitor, which went silent on OpenAQ after 14 November 2025. Nothing replaces it as a reference.
- The low-cost section is indicative. The EPA correction reads low here; the raw readings read high; only one AirGradient sensor ever ran beside the monitor. The ranking and the gradient hold under both versions; the levels are a range.
- The heating flag follows the calendar, not actual boiler or stove use. The regression shows an association that survives weather controls; it does not prove the boilers cause it. Private coal stoves, traffic and holidays also shift with the season.
- 136 of 1,901 days use modelled weather, including the last 82 days of the window.
- The weather station reports every three hours and does not measure boundary layer height, a strong driver of winter inversions.
- 2021 and 2022 have long gaps, so trends across years are weak evidence.

## How to run

Windows PowerShell, Python 3.11, from the repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then add your OpenAQ key
python -m airq all
python -m airq notebooks
```

`all` runs `fetch`, `clean`, `db`, `analyze`, `forecast`, `export`, `sensors-fetch` and `sensors` in order, prints a summary and writes every number in this README to `reports/metrics.json`. The window ends on the last day the reference monitor reported; `--end YYYY-MM-DD` sets an earlier end. Weather defaults to ISD with Open-Meteo for the gaps; `--weather isd` or `--weather open-meteo` forces one source. Without a key, the pipeline uses the archive only. `notebooks` re-runs the five notebooks on the new data. To compare yearly means with the official series, save it as `data/external/stat_gov_kz_pm25.csv` with columns `year,pm25_official`; `analyze` then writes `reports/tables/official_benchmark.csv`.

Every CSV and JSON is written as UTF-8, so names such as №182 mektep-gimnaziya stay intact.

Tests and lint: `pytest`, `ruff check .` and `ruff format --check .`

## Project structure

```
src/airq/        config, OpenAQ and weather clients, cleaning, checks, AQI, SQLite,
                 features, analysis, forecast, low-cost sensors, elevation, plots,
                 Tableau export, CLI
sql/             schema and eight analysis queries, results in reports/tables/
notebooks/       audit, patterns, heating effect, forecast, winter sensors
data/processed/  clean hourly and daily tables, low-cost sensor daily table
tableau/         extracts for the dashboard: stations, hourly, daily, monthly,
                 forecast, sensors_winter
reports/         figures, tables and metrics.json
assets/fonts/    chart fonts (Space Grotesk, DM Mono; SIL Open Font License)
tests/           pytest suite with small fixtures
```
