# SkyCast ML — Exam & Viva Complete Guide

> **Course:** Artificial Intelligence Practical Examination (`2304322L`) — MIT Academy of Engineering  
> **Assessment:** 30 Marks • Course Outcomes `CO1–CO4` • Bloom's Level `L5`  
> **Project:** Intelligent Weather Pattern Classification & Multi-Horizon Forecasting System (WEATHER-5K Aligned)

---

## 1. What We Built (High-Level Summary)
**SkyCast ML** is a full-stack Machine Learning weather intelligence platform that combines:
1. **10 Trained Scikit-Learn ML Models + Google TimesFM 3.0 (1.23 GB)** running locally on FastAPI (`api.py`).
2. **Real-Time Global Weather Telemetry** (Open-Meteo Forecast/Geocoding + live airport METAR observations via `wttr.in` — **zero paid API keys required**).
3. **Interactive React + TypeScript + Vite + Tailwind CSS v4 Dashboard** (`frontend/`) featuring:
   - **Dashboard** (strictly separated into **ML Model Predictions** and **Real-Time Location Weather**)
   - **28-Station Global Radar Map** (Leaflet + Esri Dark/Light Canvas, Satellite & Street basemaps)
   - **ML Model Lab** (interactive feature simulator + TimesFM 3.0 in 3 formats: Hover Curve, Time-Block Cards, 24h Hourly Table)
   - **Analytics** (live interactive theme-adaptive SVG charts + WEATHER-5K SOTA leaderboard)
   - **Exam Rubric** (Stages A–H checklist)

---

## 2. Dataset & Preprocessing Pipeline (`src/`)

| Stage | Module | What It Does |
|---|---|---|
| **A. Data Collection** | `src/data_collection.py` | Loads **60,000 global station records** aligned with `WEATHER-5K` across 4 balanced classes (`Cloudy`, `Rainy`, `Snowy`, `Sunny` — **15,000 each / 25.0%**). |
| **B. Descriptive Stats** | `src/descriptive_stats.py` | Computes mean, SD, skewness, kurtosis, and Pearson correlation (e.g., Temp–Dewpoint `r = +0.93`, Humidity–Visibility `r = -0.82`, Altitude–Pressure `r = -1.00`). |
| **C. Visualisation** | `src/visualization.py`, `src/generate_rubric_figures.py` | Generates **10 publication-grade (300 DPI) PNGs** in `outputs/figures/` and live interactive SVG charts in `AnalyticsCharts.tsx`. |
| **D. Preprocessing** | `src/preprocessing.py` | Missing-value median/mode imputation, **IQR outlier clipping** (`Q1 - 1.5·IQR` to `Q3 + 1.5·IQR`), One-Hot Encoding (`drop_first=True`), `StandardScaler`, `LabelEncoder`. |
| **E. Cross-Validation** | `src/cross_validation.py` | Stratified **80/20 split** (**48,000 train / 12,000 unseen test**) + **5-Fold Stratified Cross-Validation**. |

---

## 3. All ML Models Used & How Each Works

### A. 5 Supervised Multi-Class Classifiers (`models/all_models.pkl` & `weather_model.pkl`)
Predicts 4 weather classes (`Cloudy`, `Rainy`, `Snowy`, `Sunny`) in parallel and computes ensemble consensus:

| Model | Algorithm / Working Principle | Unseen Test Accuracy | ROC-AUC | Latency (ms/sample) |
|---|---|---|---|---|
| **Random Forest** *(Primary)* | Ensemble bagging of decision trees on bootstrap samples; outputs class probabilities + **Gini Feature Importance** | **100.00%** | **1.000** | `0.0058 ms` |
| **Gradient Boosting (Hist)** | Histogram-binned sequential boosting minimizing multi-class log-loss | **100.00%** | **1.000** | `0.0035 ms` |
| **Decision Tree** | Single recursive CART tree splitting on Gini impurity | **100.00%** | **1.000** | `0.0002 ms` |
| **Logistic Regression** | Linear multinomial softmax classifier on standardized features | **99.96%** | **1.000** | `0.0002 ms` |
| **SVM (RBF Kernel)** | Non-linear maximum-margin hyperplane in Radial Basis Function kernel space | **99.87%** | **1.000** | `0.0590 ms` |

### B. 3 Multi-Horizon Regressors (`models/ml_extensions.pkl`)
Three separate **`RandomForestRegressor`** models (`R² = 0.988`) predicting continuous future meteorological targets:
- **`reg_24t`:** +24h Ambient Temperature (°C)
- **`reg_72t`:** +72h Ambient Temperature (°C)
- **`reg_24p`:** +24h Sea-Level Atmospheric Pressure (hPa)

### C. 2 Unsupervised ML Models (`models/ml_extensions.pkl`)
- **`KMeans (k = 4)`:** Groups incoming atmospheric vectors into 4 learned weather regimes (`Cluster 0–3`) and measures Euclidean distance `d` from the cluster centroid.
- **`IsolationForest`:** Tree-based anomaly detector that isolates rare/extreme meteorological readings, outputting `Inlier (Normal)` vs `Outlier Anomaly` and decision score `s`.

### D. Zero-Shot Time-Series Foundation Model (`src/hf_weather_forecaster.py`)
- **`google/timesfm-3.0-pytorch` (1.23 GB, Google Research):** Takes the past **168 hours (7 days)** of live hourly temperature from Open-Meteo and produces a **24-hour zero-shot probabilistic quantile forecast** (`Median` + `P10–P90` uncertainty band) compared against observed trajectory via MAE (°C).

### E. Explainable ML (XAI) & Data Drift Monitoring (`api.py`)
- **XAI Feature Attribution:** Combines Random Forest Gini importance with live standardized deviation: $\text{Score}_i = \text{Importance}_i \times (1 + |z_i|)$, normalized to percentages.
- **Z-Score Drift Check:** Inspects $\max |z|$ across continuous features:
  - $|z| < 3.0 \rightarrow$ `In-Distribution (Healthy)`
  - $3.0 \le |z| < 4.5 \rightarrow$ `Moderate Shift`
  - $|z| \ge 4.5 \rightarrow$ `Anomaly / Drift Alert`

---

## 4. ML-Based vs. Live Location Telemetry (What Comes From Where)

| Dashboard Section | Source | Details |
|---|---|---|
| **Primary ML Classifier (`Random Forest Model`)** | **Local ML** | Pure `RandomForestClassifier` prediction & class probabilities |
| **5-Model ML Ensemble Voting** | **Local ML** | Parallel inference across all 5 classifiers + µs/ms latency |
| **Explainable ML (XAI) & Drift** | **Local ML** | Gini × `\|z\|` attributions & distribution health |
| **ML Multi-Horizon Regressors** | **Local ML** | `+24h Temp`, `+72h Temp`, `+24h Pressure` (`RandomForestRegressor`) |
| **Unsupervised ML** | **Local ML** | `K-Means` cluster regime + `IsolationForest` anomaly score |
| **TimesFM 3.0 Forecast** | **Local ML** | 168h context → 24h quantile forecast (`P10–P90`) |
| **Real-Time Location Weather** | **Live APIs** | Fuses **METAR airport ground-station** (`wttr.in`: Temp, Feels Like, Humidity, Wind, Sea-Level Pressure `pressure_msl`, Visibility, Sky Desc) + **Open-Meteo** (7-Day Forecast, Diurnal Curve, Dewpoint, Sunrise/Sunset, Peak `uv_index_max`) |
| **Radar Map Tiles & City Search** | **Live APIs** | Esri Basemap tiles + Open-Meteo Geocoding + IP geolocation |

---

## 5. Tech Stack & Architecture
- **Backend:** Python 3.11/3.14, FastAPI, Uvicorn, Scikit-Learn, Joblib, Pandas, NumPy, PyTorch, TimesFM 3.0
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS v4, Leaflet, Lucide Icons (Adaptive Light & Dark Theme)
- **Hybrid Deployment:** Frontend hosted on **Vercel** (`frontend/vercel.json` rewrites `/api/*`, `/figures/*`, `/predict*`), connected via **Cloudflare Tunnel** (`cloudflared`) to the local FastAPI backend running all 10 ML models + TimesFM 3.0.

---

## 6. Key Viva Questions & Quick Answers

1. **Why use Random Forest instead of only a Transformer / Deep Learning model?**
   - On tabular station telemetry (25–31 engineered features), Random Forest achieves **100.0% unseen accuracy** with **`0.0058 ms/sample` latency** (over **1,000× faster** than Transformers like Pyraformer/Informer on WEATHER-5K), requires no GPU, and provides native Gini feature explainability. We still include **TimesFM 3.0** for 168h continuous time-series forecasting.
2. **Why did you switch from `surface_pressure` to `pressure_msl`?**
   - Elevation lowers station surface pressure (e.g., Pune at ~560 m has `~955 hPa` surface pressure vs `~1017 hPa` sea-level pressure). Training/standardizing on sea-level pressure (`pressure_msl`) matches meteorological reports (IMD/AccuWeather) and prevents ML models from misreading normal high-elevation cities as deep storm depressions.
3. **Why did UV Index show `0` for Pune in the evening?**
   - Because Open-Meteo returns real-time solar UV (`0.0` after sunset). We also added `daily.uv_index_max` (`Peak UV`) and a `(Night)` indicator so both live and daytime peak UV are clear.
4. **How do you prevent data leakage and overfitting?**
   - Stratified **80/20** split before scaling/evaluation, **5-Fold Stratified Cross-Validation**, and evaluation on **12,000 completely unseen test samples**.
5. **How does your system handle real-world sensor anomalies or out-of-distribution inputs?**
   - Every live request runs both an **Isolation Forest** anomaly check and a **Z-score drift monitor** (`|z|`), flagging extreme or shifted inputs in real time.

---

## 7. Rubric Mapping (30 Marks)
- **Stage A (2M):** 60,000 WEATHER-5K aligned records (`src/data_collection.py`)
- **Stage B (2M):** Descriptive stats & Pearson correlation (`src/descriptive_stats.py`)
- **Stage C (2M):** 10 300-DPI figures (`outputs/figures/`) + interactive SVG charts (`AnalyticsCharts.tsx`)
- **Stage D (2M):** IQR clipping, One-Hot Encoding, `StandardScaler` (`src/preprocessing.py`)
- **Stage E (2M):** Stratified 80/20 + 5-Fold CV (`src/cross_validation.py`)
- **Stage F (4M):** Multi-paradigm training & tuning (`src/train_models.py`)
- **Stage G (8M):** 12k unseen evaluation, ROC-AUC `1.000`, WEATHER-5K leaderboard (`src/evaluate.py`)
- **Stage H (6M):** Full-stack FastAPI + React TSX deployment, 10-model suite, XAI, Drift & Safety (`api.py`, `frontend/`)
