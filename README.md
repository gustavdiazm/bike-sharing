# Bike Sharing — Hourly Demand Prediction

Regression project predicting the number of bike rentals per hour (`cnt`), using the UCI Bike Sharing dataset from the Capital Bikeshare system (Washington D.C., 2011–2012).

## Problem Statement

Given the date/hour, weather, season, and other contextual signals, predict the total bike rentals (`cnt`) for that hour.

The `casual` and `registered` columns (whose sum is exactly `cnt`) are dropped from the start, along with `dteday` and `instant`, since they don't add temporal value (that information is already captured by `yr`, `mnth`, `weekday`, and `hr`) and the first two would cause data leakage.

## Business Goals

- **Optimize bike availability:** predict hourly demand to proactively redistribute bikes, reducing station empty-outs during peak hours and overcapacity during low-demand periods.
- **Reduce operational costs:** minimize unnecessary truck-based rebalancing trips by using accurate forecasts to schedule maintenance and redistribution more efficiently.
- **Increase revenue and utilization:** enable dynamic pricing or targeted promotions during low-demand hours.
- **Enhance customer satisfaction:** ensure bikes are available when and where users need them.

## Dataset

- **Source:** UCI Bike Sharing Dataset (Capital Bikeshare, Washington D.C.)
- **Records:** 17,379 hourly rows (`hour.csv`)
- **Missing values:** 0
- **Duplicates:** 2 records

| Feature | Description |
|---|---|
| season | Season (1: winter, 2: spring, 3: summer, 4: fall) |
| yr | Year (0: 2011, 1: 2012) |
| mnth | Month (1–12) |
| hr | Hour (0–23) |
| holiday | 1 = holiday |
| weekday | Day of week (0–6) |
| workingday | 1 = working day (not weekend or holiday) |
| weathersit | 1 = clear, 2 = mist/cloudy, 3 = light rain/snow, 4 = heavy rain/snow |
| temp | Normalized temperature |
| atemp | Normalized "feels like" temperature |
| hum | Normalized humidity |
| windspeed | Normalized wind speed |
| cnt | Total rentals (target) |

## Feature Engineering

- **`rush_hour`**: boolean, `True` if the hour falls between 7–9 am or 5–7 pm.
- **`night_time`**: boolean, `True` if the hour is between 10 pm and 6 am.
- **Cyclic encoding of `hr` and `mnth`** (`hr_sin`, `hr_cos`, `mnth_sin`, `mnth_cos`): avoids the artificial jump from 23→0 in hours and 12→1 in months, capturing their cyclical nature.

## Exploratory Data Analysis (EDA)

- The target variable `cnt` shows a marked right skew; a log transformation was evaluated to bring it closer to a normal distribution.
- Individual distributions were plotted for boolean, categorical, continuous, and the newly engineered cyclic features.
- A correlation heatmap showed `temp` and `atemp` are almost perfectly correlated with each other, and time-related variables like `season` and `mnth` are also correlated.
- Scatterplots of the 4 continuous variables (`temp`, `atemp`, `hum`, `windspeed`) against `cnt` showed that higher temperature is associated with more rentals, humidity is not as strong a driver, and lower wind speed is also associated with higher demand.
- Line plots of mean `cnt` by `hr`, `weekday`, and `mnth`, split by `workingday`, showed that on working days demand peaks sharply during commute hours (morning and evening), while on non-working days the peak is broader and centered around midday.

## Preprocessing and Modeling

- **Split:** 80% train / 20% test (`random_state=42`)
- **Scaling:** `StandardScaler` applied to numeric (non-boolean) columns for scale-sensitive models (linear models, KNN); tree-based models use unscaled data.
- **Metrics evaluated:** MAE, R², MAPE, and RMSE, with **R² as the main KPI** (target: above 90%).
- **KNN K selection:** `k` values from 1 to 30 were tested using 5-fold cross-validation on the training set, to avoid data leakage into the test set.

### Models compared

| Model | MAE | R² | MAPE | RMSE |
|---|---|---|---|---|
| **Random Forest** | 24.36 | **0.9470** | 0.319 | 40.97 |
| Gradient Boosting | 34.08 | 0.9178 | 0.552 | 51.01 |
| Decision Tree | 35.22 | 0.8884 | 0.376 | 59.45 |
| KNN (k=7) | 44.15 | 0.8594 | 0.738 | 66.72 |
| Lasso | 79.67 | 0.6427 | 1.557 | 106.36 |
| Linear Regression | 79.73 | 0.6427 | 1.556 | 106.37 |
| Ridge | 79.73 | 0.6427 | 1.556 | 106.37 |

## Conclusions

- **Random Forest** is the best-performing model, with R² = 0.947 (explaining ~95% of the variability in hourly rentals) and MAE ≈ 24 bikes, sufficient for operational planning.
- Tree-based models significantly outperform linear models (+30 R² points over Linear Regression), confirming non-linear relationships between `cnt` and features like hour, weather, and interactions with `workingday`.
- An MAE of ~24 bikes per hour is operationally useful: it enables anticipating demand surges (commute-hour peaks) and planning bike redistribution accordingly.
- The relatively high MAPE (~32%) suggests the model is less precise during very low-demand periods (early mornings, bad weather), though for business purposes MAE is the more relevant metric, since the absolute number of bikes matters more than percentage error.

## Project Structure

```
├── notebook.ipynb    # EDA, feature engineering, and model comparison
├── data/
│   └── hour.csv       # Raw hourly data (17,379 rows)
└── README.md
```

## Requirements 

- pandas, numpy
- matplotlib, seaborn
- scikit-learn (LinearRegression, Ridge, Lasso, DecisionTreeRegressor, RandomForestRegressor, GradientBoostingRegressor, KNeighborsRegressor)
