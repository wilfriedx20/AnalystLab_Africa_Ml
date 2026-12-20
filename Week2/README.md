# Session Conversion Prediction - Maven Fuzzy Factory (Track 3, Machine Learning Engineering)

**AnalystLab Africa | Week 2 | E-commerce Customer Purchase Conversion Prediction**

Author: **Wilfried Kodjo TINANKPA** | Track: 3, Machine Learning Engineering

## 1. Purpose

Predict whether a website **session** of Maven Fuzzy Factory ends with an order (`converted` = 1) or not (`converted` = 0), using only information known **at the start of the session** (device, marketing source and campaign, referer, returning visitor, hour, weekday and month).

The model is a first screening tool. It is **not** a reliable prediction for each individual session: the signal in the available features is weak (see the results and limitations).

## 2. Project structure

```
Week 2/
├── Data/            Raw files + merge.parquet (see section 3, Data access)
├── Notebook/
│   ├── 01_data_preparation_eda.ipynb
│   └── 02_model.ipynb
├── Models/
│   └── conversion_model.joblib      (created by 02_model.ipynb)
├── requirements.txt
└── README.md
```

Expected input files in `Data/`: `website_sessions.csv`, `website_pageviews.csv`, `orders_mav.csv`. The original files are never modified; all work is done on copies.

## 3. Data access (Google Drive)

Some data files are too large to be pushed directly to GitHub, so they are not all stored in this repository. They are available in a shared Google Drive folder:

**[Download the data from Google Drive](https://drive.google.com/drive/folders/1IgYXDpnDkqOyIIF9mgozdnpQkBpCLTF8?usp=sharing)**

To run the notebooks:

1. Download the files from the Google Drive folder.
2. Put them in the `Data/` folder of the project (next to the `Notebook/` folder), keeping the file names listed in section 2.
3. Run the notebooks from the `Notebook/` folder, as described below.

`Data/merge.parquet` is created by Notebook 1 from the three raw files, so it can also be rebuilt locally.

## 4. Tools and setup

Python, pandas, NumPy, scikit-learn, CatBoost, Matplotlib, seaborn, Jupyter.

```
pip install -r requirements.txt
```

Each notebook also starts with a cell that runs `%pip install -r ../requirements.txt`, so the libraries can be installed from the notebook itself. Python 3.10 or later is recommended (the project was developed with Python 3.13).

**Run order:** first put the data in the `Data/` folder (see section 3), then open the notebooks from the `Notebook/` folder and run them top to bottom.

1. `01_data_preparation_eda.ipynb` reads the three raw files and writes `Data/merge.parquet`.
2. `02_model.ipynb` reads that file, compares the models, tunes the best one, evaluates it on the test set, studies the coefficients and saves the model in `Models/`.

Random seed: `SEED = 42` (CatBoost). The Random Forest has no fixed seed, so its scores can change slightly between runs.

## 5. Methodology

**Notebook 1: data preparation and EDA**

- Inspection of the three files (sessions, orders, pageviews): shapes, types, missing values, duplicates, primary keys.
- Foreign key checks: every order and every pageview has a session.
- Merge with two `left` joins starting from sessions (one row per session). The pageviews are summarised by session first, so the number of rows does not grow.
- Target `converted` built from the presence of an order. The target is imbalanced (6.83% of conversions).
- **Data leakage:** all order columns and the number of pageviews are excluded, because they are only known after (or at the end of) the session.
- Missing values: the empty `utm_*` and `http_referer` values mean "no campaign tracked" and are replaced by the categories `no_utm` and `no_referer`. No row is removed.
- Time variables: hour, weekday and month are taken from the start of the session. The year is not kept, because the conversion rate changes over time and a model cannot extrapolate it.
- Result: 472,871 sessions and 11 columns (9 features, the target and `created_at`, kept only for the time-based split).
- Exploratory analysis: target distribution, categorical variables, conversion rate by variable, time variables, change over time.

**Notebook 2: modeling**

- Target: `converted`. Features (9): `device_type`, `utm_source`, `utm_campaign`, `utm_content`, `http_referer`, `is_repeat_session`, `session_hour`, `session_weekday`, `session_month`.
- Chronological split (no shuffle): the most recent 30% of the sessions form the test set (used once). The older 70% are split again into training (80%) and validation (20%).
- Preprocessing in a scikit-learn `ColumnTransformer`, fitted on training data only: One-Hot encoding for the nominal variables, sine and cosine for the cyclic variables (hour, weekday, month).
- Models compared with a time-based cross-validation (`TimeSeriesSplit`, 5 folds): Logistic Regression, Random Forest, CatBoost.
- Metrics: accuracy, precision, recall, F1 and PR AUC (average precision, the main metric because the positive class is rare), with the gap between train and test scores to detect overfitting.
- The Logistic Regression is tuned with `GridSearchCV` (`TimeSeriesSplit`, 4 folds, PR AUC): penalty, `C`, class weights (best mean PR AUC in cross-validation: 0.088).
- The decision threshold is chosen on the validation set, among the values 0.38 to 0.93 (step 0.05).
- Evaluation on the test set (used once): classification report, confusion matrix, PR AUC, and a table of actual against predicted outcomes. Each metric is explained for the business.
- Most useful features: coefficients of the Logistic Regression.
- The pipeline and the threshold are saved with `joblib`.

## 6. Results

Cross-validation on the training set (mean of the test folds):

| Model | Accuracy | Precision | Recall | F1 | PR AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.463 | 0.083 | 0.714 | 0.148 | 0.087 |
| Random Forest | 0.933 | 0.072 | 0.001 | 0.002 | 0.078 |
| CatBoost | 0.610 | 0.082 | 0.490 | 0.139 | 0.083 |

- **Random Forest** is rejected: strong overfitting (PR AUC 0.313 on train against 0.078 on test) and it almost never predicts a purchase. Its high accuracy only comes from the class imbalance.
- **CatBoost** is rejected: the recall is unstable between train and test, and its scores are lower than the Logistic Regression.
- **Logistic Regression** is selected: the most stable model (train and test scores are close) and the best PR AUC and F1.

Final model: **Logistic Regression** (`penalty="l2"`, `C=0.1`, balanced class weights), decision threshold **0.38**.

| Evaluation | Precision | Recall | F1 | PR AUC |
|---|---|---|---|---|
| Validation | 0.09 | 0.83 | 0.16 | 0.090 |
| **Test** | **0.10** | **0.86** | **0.18** | **0.106** |

The model finds most of the real purchases (high recall) but also flags many sessions that do not convert (low precision), so it is useful as a first screening tool only. At threshold 0.38 it flags 69% of the test sessions, which is why the accuracy is low (0.39 on validation, 0.37 on test).

Validation and test scores are close, so the model is stable over time. The test scores are slightly higher partly because the purchase rate is higher in the test period (8.1% against 7.0% in validation), not only because the model is better.

**Reference point.** A model that flags every session has a precision equal to the purchase rate, and a random model has a PR AUC equal to it (7.0% on validation, 8.1% on test). With a test precision of 0.10 and a test PR AUC of 0.106, the model is only a modest improvement over this reference.

## 7. Using the saved model

The pipeline uses the function `cyclic_transform`, which must be defined before loading the file.

```python
import joblib, numpy as np, pandas as pd

def cyclic_transform(X, period):   # same function as in 02_model.ipynb
    X = np.asarray(X, dtype=float)
    return np.hstack([np.sin(2*np.pi*X/period), np.cos(2*np.pi*X/period)])

saved = joblib.load("Models/conversion_model.joblib")

session = {
    "device_type": "mobile", "utm_source": "gsearch", "utm_campaign": "nonbrand",
    "utm_content": "g_ad_1", "http_referer": "https://www.gsearch.com",
    "is_repeat_session": 0, "session_hour": 14,
    "session_weekday": "Tuesday", "session_month": "June",
}
proba = saved["pipeline"].predict_proba(pd.DataFrame([session]))[0, 1]
print(proba, proba >= saved["threshold"])   # probability of purchase, and the decision
```

## 8. Assumptions and limitations

- The features are weak for this prediction. They describe the device, the marketing source, the time and whether the visitor is returning, but not what the visitor does on the site. Even CatBoost, a more flexible model, did not do better than the Logistic Regression: the limit probably comes from the information in the features, not from the model.
- Some features are redundant: `utm_content` is a mix of `utm_source` and `utm_campaign`, and `http_referer` follows `utm_source` for sessions with a campaign.
- The conversion rate changes over time, and some categories (campaigns, sources) only exist in part of the period. A time-based split is used for this reason, and the test set is harder to predict than a random one.
- The results are statistical associations, not causal effects.
- **Data note on `website_pageviews.csv`:** the file contains exactly 1,048,575 rows, which is the row limit of spreadsheet software, so it appears truncated. It stops on 16 January 2015, while the sessions go until 19 March 2015. For this reason `landing_page` is not used as a feature. The sessions without a pageview are not sessions without visits.
- The decision threshold (0.38) is the lowest threshold tested on the validation set; it gave the best F1. The thresholds 0.38, 0.43 and 0.48 give identical results, and the best value is at the edge of the grid, so the true optimum may be lower and was not searched.
- The saved file needs the function `cyclic_transform` to be loaded (see section 7). The model does not use any information from after the session.

**Information that would improve performance:** the full pageviews file (landing page), features known at the start of the session such as the number of previous sessions of the same visitor, and removing the redundant features seen in the coefficients. Other improvements: extending the threshold grid below 0.38, tuning CatBoost and Random Forest with a time-based search, and choosing the threshold from a business cost instead of F1.

## 9. Contribution to the overall project

This track delivers the **conversion prediction prototype**: a documented and prepared dataset (`merge.parquet`, one row per session) and a model that estimates whether a session ends with an order. No integration with another track is claimed in this repository unless it is documented separately.

## 10. Sources

- Dataset: Maven Fuzzy Factory (`website_sessions.csv`, `website_pageviews.csv`, `orders_mav.csv`), provided by AnalystLab Africa.
- Data files hosted on Google Drive because of their size: https://drive.google.com/drive/folders/1IgYXDpnDkqOyIIF9mgozdnpQkBpCLTF8?usp=sharing
- Libraries: pandas, NumPy, scikit-learn, CatBoost, Matplotlib, seaborn.

#AnalystLabAfrica
