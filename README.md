# Baltic Power Price Compass

An exploratory data analytics project investigating wholesale electricity prices across Latvia, Lithuania and Estonia, with historical weather data for Riga.

The project combines electricity market data from the Elering API with historical weather data from Open-Meteo to explore price behaviour, market differences, volatility, extreme events and weather-price associations.

**Author:** Rohith Goud Gargula

## Project Scope

- Compare wholesale electricity prices across the three Baltic countries.
- Explore hourly, daily, weekly and seasonal price patterns.
- Examine negative prices and extreme price events.
- Compare price differences between Baltic markets.
- Explore associations between Riga weather conditions and Latvian electricity prices.

## Data Sources

### Electricity Market Data
- Source: Elering Dashboard API
- API: https://dashboard.elering.ee/api/nps/price
- Markets: Latvia (LV), Lithuania (LT) and Estonia (EE)
- Unit: EUR/MWh
- Original hourly and 15-minute market intervals are standardised to hourly observations.

### Weather Data
- Source: Open-Meteo Historical Weather API
- Location: Riga, Latvia
- Coordinates: 56.95, 24.11
- Weather model: ERA5 historical reanalysis
- Variables: temperature, relative humidity, precipitation, wind speed, shortwave radiation and cloud cover.

## Data Processing and Methodology
- Standardise timestamps using UTC as the canonical time reference.
- Aggregate quarter-hour electricity prices into hourly averages where required.
- Validate missing values, duplicate records and hourly coverage.
- Merge hourly electricity prices with historical Riga weather observations.
- Preserve valid negative electricity prices.
- Exclude incomplete UTC days from full-day comparisons.
- Match timestamps exactly when calculating cross-market price spreads.

### Important Methodological Notes
- Wholesale electricity prices are not household retail electricity bills.
- Historical ERA5 weather observations are not weather forecasts.
- Riga weather observations are analysed against Latvia prices only; repeated weather rows across countries are not treated as independent observations.
- Statistical associations do not establish causation.

## Exploratory Data Analysis Findings

The analysis covers hourly wholesale electricity prices across the three Baltic markets and examines their relationship with historical Riga weather conditions.

### Market Price Overview
- Lithuania recorded the highest average price: approximately 94.71 EUR/MWh.
- Estonia recorded the lowest average price: approximately 85.29 EUR/MWh.
- Latvia's average price was approximately 93.67 EUR/MWh.
- Negative wholesale electricity prices occurred in all three markets.

### Volatility and Extreme Prices
- Lithuania recorded the highest average rolling price volatility in the analysed period.
- Lithuania also had the highest negative-price observation share, approximately 1.67%.
- Extreme price observations were identified using a separate 99th-percentile threshold for each market.

### Weather Associations
- Shortwave radiation had the strongest absolute Pearson correlation with Latvian electricity prices among the six weather variables examined (approximately -0.278).
- Wind speed and temperature also showed negative Pearson associations.
- These are descriptive associations, not evidence that weather variables cause price changes.

### Statistical Comparison
- A Kruskal-Wallis test indicated statistically detectable differences among the three market price distributions (p approximately 6.72e-62).
- The epsilon-squared effect size was approximately 0.00354, indicating a small effect.
- Statistical significance should be interpreted alongside effect size and the time-dependent nature of electricity prices.
## Day-Ahead Electricity Price Forecasting
### Forecasting Objective
The project extends exploratory analysis into a supervised machine-learning task: forecasting hourly day-ahead electricity prices in Latvia, Lithuania and Estonia.
The initial modelling experiment uses historical electricity prices and calendar information. Historical ERA5 weather observations are excluded because they are not weather forecasts available at prediction time.
### Dataset Construction
- Source: Elering electricity price API.
- Markets: Latvia (LV), Lithuania (LT) and Estonia (EE).
- Target: hourly electricity price (EUR/MWh).
- Forecast horizon: the following local delivery day.
- UTC timestamps are retained as the canonical reference, with Europe/Riga local-time features.
- Daylight-saving transitions, including 23-hour and 25-hour delivery days, are handled explicitly.
- Negative electricity prices are retained.
The forecasting dataset contains **78,408 market-hour observations**, with 26,136 observations per market.
Chronological split by delivery date:
| Dataset | Observations | Delivery dates |
|---|---:|---|
| Training | 54,864 | 13 Dec 2023 – 12 Jan 2026 |
| Validation | 11,733 | 13 Jan 2026 – 24 Jun 2026 |
| Test | 11,811 | 25 Jun 2026 – 5 Dec 2026 |
The final test period includes an incomplete December segment. The splits are chronological rather than random.
### Feature Engineering
The forecasting dataset includes:
- Previous known electricity price.
- 24-hour and 168-hour historical price lags.
- Rolling 24-hour and 168-hour price statistics.
- Hour, weekday, month and weekend indicators.
- Cyclical calendar encodings.
- UTC offset information.
- Market-zone indicators.
Historical rolling statistics are constructed using observations preceding the target delivery day.
### Models Evaluated
Two baseline methods and three machine-learning algorithms were evaluated:
1. Persistence baseline.
2. 168-hour naive baseline.
3. Ridge Regression.
4. Random Forest Regressor.
5. HistGradientBoosting Regressor.
Ridge Regression was selected using validation MAE and refitted using the combined training and validation datasets before final testing.
### Final Test Results
| Model | MAE (EUR/MWh) | RMSE (EUR/MWh) | R² | WAPE |
|---|---:|---:|---:|---:|
| Ridge Regression | 48.06 | 64.22 | 0.550 | 43.89% |
| Persistence | 58.63 | 80.28 | 0.297 | 53.53% |
| 168-hour naive | 73.04 | 100.49 | -0.102 | 66.69% |
Ridge Regression achieved approximately **18.0% lower MAE than persistence** and **34.2% lower MAE than the 168-hour naive baseline** on the held-out test period.
The selected model also achieved lower MAE than both baselines in each of the three markets.
### Critical Error Analysis
Further analysis examined performance by market, delivery hour, month, negative-price observations and high-price events.
Key findings:
- Test MAE varied across markets, from approximately €45.89/MWh in Estonia to €50.34/MWh in Lithuania.
- Prediction errors were higher during evening hours, particularly around 20:00–22:00 local time.
- Monthly MAE increased during September–November 2026 compared with earlier test months.
- High-price events were substantially more difficult to predict. Their overall Ridge Regression MAE was approximately €129.87/MWh.
- The model tended to underpredict high-price events, despite outperforming both baselines within the high-price subset.
- Negative-price observations were relatively few, so MAE and RMSE are more informative than percentage-based metrics for that subset.
These findings indicate that historical price and calendar features provide useful predictive information, but the model does not fully capture sudden price spikes and changing market conditions.
### Limitations
- The model uses historical prices and calendar features, not future weather forecasts or power-system fundamentals.
- High-price events remain difficult to predict.
- The validation-to-test performance gap suggests that generalisation can deteriorate when market conditions change.
- The evaluation is historical and does not establish operational forecasting performance.
- The forecast issue-time assumption and availability of all input observations must be verified against the relevant day-ahead market publication schedule before operational deployment.
### Reproducibility
The main machine-learning workflow is implemented in:
- `scripts/25_build_day_ahead_dataset.py`
- `scripts/26_train_compare_models.py`
- `scripts/27_deep_error_analysis.py`
Forecasting evaluation tables, prediction outputs, summary files and figures are stored in `reports/forecasting/`.
The processed forecasting dataset and trained model artifacts are excluded from GitHub through `.gitignore`. They can be regenerated by running the workflow scripts after obtaining the required source data.
## Technology Stack
- Python 3.11
- Pandas and NumPy
- Matplotlib and Seaborn
- SciPy
- Jupyter Notebook
- Elering API
- Open-Meteo Historical Weather API
- Git and GitHub
## Project Structure

- data/raw/ - Original downloaded datasets
- data/processed/ - Cleaned and merged datasets
- notebooks/ - Exploratory data analysis notebooks
- scripts/ - Data collection, validation and notebook preparation scripts
- reports/figures/ - Exported charts and visualisations
- reports/tables/ - Analytical summary tables
- reports/final_report/ - Final project report
- models/ - Model storage for future development
- src/ - Reusable source code
- app/ - Future interactive dashboard
- tests/ - Project validation tests
## Current Project Status
### Completed
- Historical electricity data collection for Latvia, Lithuania and Estonia.
- Historical Riga weather data collection.
- Data quality checks and hourly data standardisation.
- Electricity and weather dataset integration.
- Exploratory data analysis and market comparisons.
- Price volatility and extreme-event analysis.
- Cross-market correlation and price-spread analysis.
- Riga weather correlation analysis.
- Statistical comparisons and exported analytical findings.
- Day-ahead forecasting dataset construction.
- Chronological training, validation and test splitting.
- Baseline and machine-learning model comparison.
- Ridge Regression model selection and held-out test evaluation.
- Market-level, hourly, monthly and high-price event error analysis.
### Future Development
- Verify the operational forecast issue time against official day-ahead market publication schedules.
- Investigate additional forecasting features using information available at forecast time.
- Explore price-spike detection and uncertainty estimation using training and validation data.
- Evaluate model stability through additional chronological backtesting.
- Develop an interactive Streamlit dashboard.
- Investigate practical applications for electricity-market participants.

## Author

**Rohith Goud Gargula**

Master's in Data Analytics and Artificial Intelligence
Transport and Telecommunication Institute (TSI), Riga, Latvia
## Dataset Coverage

- Combined electricity-weather dataset: 78,981 hourly market observations.
- Markets: Latvia, Lithuania and Estonia.
- Electricity data coverage: 5 December 2023 to 5 December 2026.
- Weather data coverage: 5 December 2023 to 30 November 2026.
- The final electricity date is partial and should not be interpreted as a complete day.
- Weather observations are available for Riga, Latvia.
