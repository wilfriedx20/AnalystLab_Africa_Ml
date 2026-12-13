# Airbnb Listing Price Prediction (Track C, Machine Learning)

**AnalystLab Africa | Week 1 | Airbnb Market Intelligence, Listing Pricing and Guest Experience Analytics Platform**

Author: **Wilfried Kodjo TINANKPA** | Track: C, Machine Learning

## 1. Purpose

Estimate the **advertised nightly price** of an Airbnb listing from its characteristics (city, room type, capacity, bedrooms, location, host and review indicators) using machine learning.

The model supports market analysis and price estimation. It is **not** a guaranteed pricing recommendation and **not** a prediction of revenue, occupancy or profit: the data contains no bookings, stays or realised income.

## 2. Project structure

```
Week 1/
├── Data/            Raw files (not uploaded to GitHub) + Listings_clean.parquet
├── Notebook/
│   ├── 01_data_preparation_eda.ipynb
│   └── 02_price_prediction_modeling.ipynb
├── Models/
│   └── airbnb_price_model.joblib      (created by Notebook 2)
├── Document/        Reports, presentation
├── requirements.txt
└── README.md
```

Expected input files in `Data/`: `Listings.csv`, `Reviews.csv`, `Listings_data_dictionary.csv`, `Reviews_data_dictionary.csv` (the dictionaries were renamed without the "(1)" suffix). The original files are never modified; all work is done on copies.

**Data access:** the data files are too large to be pushed to GitHub. The complete project folder, including the data, is available on Google Drive: [Week 1 - Google Drive](https://drive.google.com/drive/folders/1a4g_w--1h3O3d1UcV3-S5WE3pQOfQYBA). Download the files and place them in `Data/` before running the notebooks.

## 3. Tools and setup

Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, Matplotlib, seaborn, Jupyter. No spreadsheet software was used (no-Excel policy).

```
pip install -r requirements.txt
```

Python **3.12 or later** is recommended (some notebook cells use nested quotes inside f-strings). scikit-learn **1.4 or later** is required.

**Run order:** open the notebooks from the `Notebook/` folder and run them top to bottom.

1. `01_data_preparation_eda.ipynb` reads the raw files and writes `Data/Listings_clean.parquet`.
2. `02_price_prediction_modeling.ipynb` reads that file, trains and compares the models, and saves the final pipeline in `Models/`.

Random seed: `SEED = 42` (split, cross-validation and models).

## 4. Methodology

**Notebook 1: data preparation and EDA**

- Inspection of the four files and of the two data dictionaries.
- Primary key check on Listings, foreign key check Reviews to Listings, investigation of repeated `review_id` (nothing is deleted automatically).
- Validity rules on listings (positive prices and night limits, rating <= 100, bedrooms <= 20, maximum stay <= 365 nights, minimum stay <= maximum stay). The impact of each rule is measured on the raw file.
- Missing values: rows with a missing review score or bedroom count are excluded; host response and acceptance fields (about 30-41% missing) and `district` (85% missing) are dropped.
- **Currency:** prices are in local currencies and there is no currency field. A **standardised-price model** is used: each city is mapped to its local currency (an assumption) and prices are converted to EUR with ECB reference rates of **26 June 2026**. Source: <https://www.ecb.europa.eu/stats/exchange/eurofxref/shared/pdf/2026/06/20260626.pdf>
- Extreme prices: listings above **300 EUR per night** are removed (judgement-based threshold).
- Target leakage: the local-currency `price` is dropped once the EUR `target` is built. Identifiers and free-text host fields are dropped (no unnecessary personal information).
- Result: 68,846 listings and 12 columns (24.6% of the 279,712 raw listings).

**Notebook 2: price prediction**

- Target: advertised nightly price in EUR. Features (11): city, room type, accommodates, bedrooms, minimum nights, maximum nights, review score, latitude, longitude, instant bookable, host identity verified.
- Split: 20% held-out test set (used once), then the remaining 80% is split into training (80%) and validation (20%). 5-fold cross-validation on the training set.
- Preprocessing in a scikit-learn `ColumnTransformer` (imputation, scaling, one-hot and ordinal encoding), fitted on training data only.
- Baseline: `DummyRegressor` (mean price). Models: Linear Regression, LightGBM, XGBoost; the two boosting models are tuned with `GridSearchCV`.
- Metrics: MAE, RMSE, R2 (in EUR), plus error analysis by city in EUR and local currency.

## 5. Results

| Model | Evaluation | MAE (EUR) | RMSE (EUR) | R2 |
|---|---|---|---|---|
| Baseline (mean price) | CV | 41.539 | 55.377 | 0.000 |
| Linear Regression | CV | 29.134 | 41.251 | 0.445 |
| LightGBM (tuned) | CV | 23.069 | 34.687 | 0.608 |
| XGBoost (tuned) | CV | 23.153 | 34.712 | 0.607 |
| **Final model: LightGBM (tuned)** | **Held-out test** | **23.059** | **34.754** | **0.608** |

The final model has a typical error of about 23 EUR per night, against 41.5 EUR for the baseline (test RMSE 37% lower than the baseline). City is the most important feature, followed by bedrooms, location, room type and capacity. Details, learning curves, error analysis and per-city results are in Notebook 2.

**Success criteria** (defined in the notebooks): the model beats the baseline by at least 30% in RMSE, R2 >= 0.55 on the test set, test RMSE within 5% of validation RMSE, MAE reported for each of the 10 cities, and the saved pipeline is reusable. See Notebook 2 for the results.

## 6. Using the saved model

```python
import joblib, pandas as pd

model = joblib.load("Models/airbnb_price_model.joblib")

listing = {
    "city": "Paris", "room_type": "Entire place", "accommodates": 2, "bedrooms": 1,
    "minimum_nights": 2, "maximum_nights": 30, "review_scores_rating": 95.0,
    "latitude": 48.8566, "longitude": 2.3522,
    "instant_bookable": "t", "host_identity_verified": "t",
}
print(model.predict(pd.DataFrame([listing]))[0])   # advertised price in EUR
```

Notebook 2 (section *Using the Saved Model*) provides `predict_price()`, which validates the inputs first (known city and room type, accommodates >= 1, bedrooms >= 0, review score between 0 and 100) and clips negative predictions to 0. Valid cities: Istanbul, Bangkok, Mexico City, Rio de Janeiro, Cape Town, Hong Kong, Rome, Sydney, New York, Paris. Valid room types: Shared room, Private room, Hotel room, Entire place.

## 7. Assumptions and limitations

- The model predicts **advertised prices**, not revenue, occupancy, profitability or guest sentiment. Results are statistical associations, not causal effects.
- The city-to-currency mapping is an assumption. **One static exchange rate** is applied per currency and the price collection date is unknown. This probably distorts converted prices in high-inflation markets (the average converted price in Istanbul is very low, and the relative error there is the highest).
- Valid only for listings up to **300 EUR per night**, with a review score, a bedroom count and a maximum stay of at most 365 nights. Only 24.6% of the raw listings are retained, so the model does not represent the others.
- A random split is used and `host_id` was removed, so listings of the same host may appear in both training and test sets; performance may be slightly optimistic.
- `city` is ordinally encoded with a manually defined order (suits tree-based models better than Linear Regression); the order was chosen by looking at the full dataset (small leakage risk).
- Errors grow with price: expensive listings tend to be underpredicted, and the raw model can output negative values (clipped to 0 at inference).
- Reviews data has no text and no individual ratings: no sentiment analysis. It is used only for integrity checks, not as a model input.
- **Data note on `Reviews.csv`:** the loaded file contains 1,048,575 rows, whereas the project brief states 5,373,143. This number equals the row limit of spreadsheet software, so the file appears truncated. The integrity checks in Notebook 1 (no repeated `review_id`, 11.7% of listings with at least one review) therefore apply to this partial file only and are inconclusive for the full dataset. The price model does not use Reviews, so it is not affected.

**Information that would improve performance:** parsed amenities, property type, bathrooms, host tenure and portfolio size, price collection dates with matching exchange rates, seasonality, distance to the city centre. Other improvements: model the log of the price, city-specific models, prediction intervals.

## 8. Contribution to the overall project

This track delivers the **price prediction prototype** of the platform: a documented dataset (`Listings_clean.parquet`) and a saved model that estimates the advertised price in EUR. No integration with another track is claimed in this repository unless it is documented separately in `Document/`. Definitions used here: *advertised price* = nightly price in EUR converted with the rates above; *listing count* in this work refers to the 68,846 cleaned listings, not to the 279,712 raw listings.

## 9. Sources

- Dataset: Airbnb Listings and Reviews Dataset (`Listings.csv`, `Reviews.csv` and the two data dictionaries), provided by AnalystLab Africa.
- Exchange rates: European Central Bank, euro foreign exchange reference rates, 26 June 2026 (link above).
- Libraries: pandas, NumPy, scikit-learn, LightGBM, XGBoost, Matplotlib, seaborn.

#AnalystLabAfrica
