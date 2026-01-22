# Store Sales - Time Series Forecasting

Kaggle Store Sales Time Series Forecasting competition.

## Goal
Forecast daily sales for multiple stores and product families.

## Evaluation
RMSLE

## Approach
- EDA
- Baseline model
- Time series cross-validation
- Feature engineering


## フェーズ構成
A. データ理解・可視化（EDA）
B. ベースライン（単純モデル）
C. 時系列CV + 特徴量
D. 高度化（GBDT / Deep Learning）



Step A-1️⃣ データ読み込み（全部一度に）
Step A-2️⃣ train の基本構造を把握（超重要）
Step A-3️⃣ 日付範囲と予測期間
Step A-4️⃣ シリーズ数を把握（モデル設計の土台）
Step A-5️⃣ 売上の時系列を「1系列」見てみる
Step A-6️⃣ 祝日・油価格の意味を確認
Step A-7️⃣ EDA のまとめ（README/ノートに書く）

・本コンペは store × family ごとの多系列時系列予測問題である
・売上はゼロが多く RMSLE のため log1p 変換が有効
・明確な週次・年次季節性が存在する
・test は未来15日であり lag / rolling 特徴量が重要
・外生変数（oil, holidays, store metadata）が利用可能






## Data

- `train.csv`: historical sales with `store_nbr`, `family`, `date`, `sales`, `onpromotion`
- `test.csv`: future dates to forecast (15 days)
- `stores.csv`: store metadata
- `oil.csv`: daily oil price (missing values exist)
- `holidays_events.csv`: holidays/events calendar

> Raw data files are excluded from git via `.gitignore` to keep the repository lightweight and reproducible.

## Evaluation Metric

- **RMSLE** (Root Mean Squared Logarithmic Error)

Because the metric is log-based and sales include many zeros, models are trained on `log1p(sales)` and predictions are transformed back by `expm1`.

## Approach

### 1) EDA (notebooks/01_eda.ipynb)
Key findings:
- This is a **multi-series time series** problem: each series is defined by `(store_nbr, family)`.
- Sales show strong **weekly seasonality** and longer-term trends.
- External covariates exist (oil price, holidays, store metadata), but a strong baseline is possible using time-based features.

### 2) Baseline 1: Day-of-week mean
A simple yet leakage-free baseline:
- For each `(store_nbr, family, day_of_week)`, predict the mean sales from training data.
- Fallback to series mean when needed.

Results:
- Public LB: **0.66855**
- Holdout CV (last 30 days): **0.67651**

### 3) Baseline 2: Lag features + LightGBM
Stronger baseline using lag features:
- Build features on concatenated `train + test` to correctly compute lags for test dates.
- For each series `(store_nbr, family)`, compute:
  - `lag_7`: sales shifted by 7 days
  - `lag_14`: sales shifted by 14 days
  - `dow`: day of week

Model:
- LightGBM regression trained on `log1p(sales)`.

Leakage prevention:
- Lag features are computed by sorting by date within each series and applying `shift(lag)`,
  ensuring only past information is used.

Results:
- Public LB: **0.54974**
- Holdout CV (last 30 days): **0.48846**

## Reproducibility

- Python version and dependencies are listed in `requirements.txt`.
- Path handling uses relative paths / `pathlib` so that notebooks run on different machines.

## How to Run

1. Place Kaggle CSVs into `data/raw/`
2. Run EDA:
   - `notebooks/01_eda.ipynb`
3. Train and generate submission:
   - `notebooks/02_baseline.ipynb`
4. Submission files are saved under `submissions/`

## Next Steps

- Add `onpromotion` as a feature (expected strong signal)
- Add rolling statistics (e.g., 7-day rolling mean)
- Replace single holdout with time series cross-validation (multiple folds)
- Incorporate holiday and oil features carefully



## Notes

Time series competitions often fail due to leakage and improper validation.
This project prioritizes (1) leakage-free feature construction and (2) time-aware validation,
and confirms consistency between local CV and public leaderboard improvements.
