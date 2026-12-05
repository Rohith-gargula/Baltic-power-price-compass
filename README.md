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

### Planned Future Development
- Develop an interactive Streamlit dashboard.
- Investigate forecasting models using only information available at prediction time.
- Evaluate forecasting models against suitable baseline methods.
- Explore practical applications for electricity consumers.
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
