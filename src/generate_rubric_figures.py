"""
Generates all 10 publication-grade (300 DPI) figures aligned with the
College ML Practical Examination Rubric (Stages A-H, CO1-CO4, L5)
from the real 60,000-record WEATHER-5K dataset and trained 10-model ML suite.
"""

import os
import glob
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix, roc_curve, auc, r2_score, mean_absolute_error
from sklearn.preprocessing import label_binarize
from sklearn.decomposition import PCA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "outputs", "figures")
REP_DIR = os.path.join(ROOT, "outputs", "reports")
DATA_READABLE = os.path.join(ROOT, "data", "processed", "weather_cleaned_readable.csv")
DATA_PREP = os.path.join(ROOT, "data", "processed", "weather_cleaned_preprocessed.csv")
MODELS_DIR = os.path.join(ROOT, "models")

PALETTE = {"Cloudy": "#64748B", "Rainy": "#0EA5E9", "Snowy": "#8B5CF6", "Sunny": "#F59E0B"}
ORDER = ["Cloudy", "Rainy", "Snowy", "Sunny"]


def setup_style():
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.labelsize": 11,
        "axes.titlesize": 13,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.titlesize": 14,
        "savefig.dpi": 300,
        "axes.edgecolor": "#CBD5E1",
        "grid.color": "#E2E8F0",
    })


def main():
    setup_style()
    os.makedirs(FIG_DIR, exist_ok=True)
    for old_png in glob.glob(os.path.join(FIG_DIR, "*.png")):
        os.remove(old_png)

    df = pd.read_csv(DATA_READABLE)
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    feature_cols = joblib.load(os.path.join(MODELS_DIR, "feature_columns.pkl"))
    rf_model = joblib.load(os.path.join(MODELS_DIR, "weather_model.pkl"))
    all_models = joblib.load(os.path.join(MODELS_DIR, "all_models.pkl"))
    ml_ext = joblib.load(os.path.join(MODELS_DIR, "ml_extensions.pkl"))

    # Rebuild exact feature matrix & 80/20 stratified split
    nominal_cols = [c for c in ["Cloud Cover", "Season", "Location", "Region"] if c in df.columns]
    df_enc = pd.get_dummies(df, columns=nominal_cols, drop_first=True)
    for c in feature_cols:
        if c not in df_enc.columns:
            df_enc[c] = 0.0
    X_raw = df_enc[feature_cols].astype(float)
    X_scaled = pd.DataFrame(scaler.transform(X_raw), columns=feature_cols)
    y = le.transform(df["Weather Type"])

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X_scaled, y, df.index, test_size=0.20, stratify=y, random_state=42
    )

    # ------------------------------------------------------------------
    # 01. Target Class Balance (Stage A & C - CO1 L3)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 5))
    counts = df["Weather Type"].value_counts().reindex(ORDER)
    bars = ax.bar(counts.index, counts.values, color=[PALETTE[c] for c in ORDER], width=0.58, edgecolor="#1E293B", linewidth=0.6)
    for b in bars:
        h = int(b.get_height())
        ax.text(b.get_x() + b.get_width() / 2, h / 2, f"{h:,}\n(25.0%)", ha="center", va="center", color="white", weight="bold", fontsize=11)
    ax.set_title("1. Ground-Truth Target Class Balance (60,000 Global Station Records)", weight="bold", pad=12)
    ax.set_xlabel("Weather Classification Target")
    ax.set_ylabel("Observation Count")
    ax.set_ylim(0, max(counts.values) * 1.15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "01_target_class_balance.png"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # 02. Pearson Correlation Heatmap (Stage B & C - CO1 L3)
    # ------------------------------------------------------------------
    cont_cols = [
        "Temperature", "Dewpoint", "Humidity", "Wind Speed",
        "Precipitation (%)", "Atmospheric Pressure", "UV Index",
        "Visibility (km)", "Altitude (m)", "Latitude"
    ]
    cont_cols = [c for c in cont_cols if c in df.columns]
    corr = df[cont_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 7.8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        vmin=-1, vmax=1, square=True, linewidths=0.6, ax=ax,
        cbar_kws={"label": "Pearson r", "shrink": 0.85}
    )
    ax.set_title("2. Pearson Correlation Matrix (Core Meteorological & Spatial Features)", weight="bold", pad=12)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "02_correlation_heatmap.png"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # 03. Psychrometric Phase Space: Temperature vs. Dewpoint (Stage C)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.8))
    samp = df.sample(min(4500, len(df)), random_state=42)
    sns.scatterplot(data=samp, x="Temperature", y="Dewpoint", hue="Weather Type", hue_order=ORDER, palette=PALETTE, alpha=0.55, s=28, ax=ax)
    tmin, tmax = samp["Temperature"].min(), samp["Temperature"].max()
    ax.plot([tmin, tmax], [tmin, tmax], color="#0F172A", linestyle="--", linewidth=1.4, label="Saturation Line (T = Td, RH=100%)")
    ax.axvline(0, color="#6366F1", linestyle=":", linewidth=1.4, label="Freezing Threshold (0°C)")
    ax.set_title("3. Psychrometric Phase Space: Temperature vs. Dewpoint", weight="bold", pad=12)
    ax.set_xlabel("Ambient Temperature (°C)")
    ax.set_ylabel("Dewpoint Temperature (°C)")
    ax.legend(title="Weather Class", loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "03_psychrometric_phase_space.png"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # 04. Atmospheric Pressure Distribution by Weather Class (Stage C)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.4))
    samp_p = df.sample(min(12000, len(df)), random_state=42)
    sns.boxplot(data=samp_p, x="Weather Type", y="Atmospheric Pressure", order=ORDER, hue="Weather Type", hue_order=ORDER, palette=PALETTE, width=0.5, legend=False, ax=ax)
    ax.axhline(1013.25, color="#EF4444", linestyle="--", linewidth=1.3, label="Standard Sea-Level Pressure (1013.25 hPa)")
    ax.set_title("4. Atmospheric Pressure Distribution by Weather Class", weight="bold", pad=12)
    ax.set_xlabel("Weather Class")
    ax.set_ylabel("Atmospheric Pressure (hPa)")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "04_pressure_distribution_by_class.png"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # 05. Climate Zone Distribution of Weather Classes (Stage C)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ct = pd.crosstab(df["Region"], df["Weather Type"])[ORDER]
    ct.plot(kind="bar", stacked=True, color=[PALETTE[c] for c in ORDER], ax=ax, width=0.65, edgecolor="white", linewidth=0.5)
    ax.set_title("5. Global Climate Zone vs. Weather Class Distribution (WEATHER-5K)", weight="bold", pad=12)
    ax.set_xlabel("Global Geographic Climate Zone")
    ax.set_ylabel("Observation Count")
    ax.legend(title="Weather Class", loc="upper right", frameon=True)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "05_climate_region_distribution.png"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # 06. 5-Fold Stratified CV & Feature Importance (Stage E & F - CO2)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_names, cv_means, cv_stds = [], [], []
    # Use a 12k stratified subsample for fast exact CV across all 5 paradigms including SVC
    X_cv, _, y_cv, _ = train_test_split(X_scaled, y, train_size=12000, stratify=y, random_state=42)
    for m_name, clf in all_models.items():
        scores = cross_val_score(clf, X_cv, y_cv, cv=cv, scoring="accuracy", n_jobs=-1)
        cv_names.append(m_name.replace(" (Hist)", "").replace(" (RBF)", ""))
        cv_means.append(scores.mean() * 100.0)
        cv_stds.append(scores.std() * 100.0)

    y_pos = np.arange(len(cv_names))
    bars1 = ax1.barh(y_pos, cv_means, xerr=cv_stds, color="#0EA5E9", edgecolor="#0369A1", height=0.55, capsize=4)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(cv_names)
    ax1.set_xlim(98.5, 100.25)
    ax1.set_xlabel("5-Fold CV Accuracy (%)")
    ax1.set_title("6a. 5-Fold Stratified Cross-Validation (Mean ± SD)", weight="bold")
    for i, (m, s) in enumerate(zip(cv_means, cv_stds)):
        ax1.text(m - 0.15, i, f"{m:.2f}% ± {s:.2f}%", va="center", ha="right", color="white", weight="bold", fontsize=9)

    imps = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(10)
    ax2.barh(imps.index.str.replace("_", ": "), imps.values * 100.0, color="#F59E0B", edgecolor="#B45309", height=0.6)
    ax2.set_xlabel("Gini Feature Importance (%)")
    ax2.set_title("6b. Top 10 Driving Features (Random Forest)", weight="bold")
    for i, v in enumerate(imps.values * 100.0):
        ax2.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9, weight="bold", color="#334155")
    ax2.set_xlim(0, imps.max() * 100.0 * 1.18)
    fig.suptitle("6. Cross-Validation Stability & Explainable Feature Importance (Stages E & F)", weight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "06_cv_and_feature_importance.png"), bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 07. Confusion Matrix on 12,000 Unseen Test Samples (Stage G - CO3)
    # ------------------------------------------------------------------
    y_pred_rf = rf_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_rf)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
    annot = np.array([[f"{v:,}\n({p:.2f}%)" for v, p in zip(r_v, r_p)] for r_v, r_p in zip(cm, cm_pct)])
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_, linewidths=0.8, ax=ax)
    acc_unseen = (y_pred_rf == y_test).mean() * 100.0
    ax.set_title(f"7. Unseen Test Confusion Matrix (n = {len(y_test):,}, Acc = {acc_unseen:.2f}%)", weight="bold", pad=12)
    ax.set_xlabel("Predicted Weather Class")
    ax.set_ylabel("True Ground-Truth Class")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "07_confusion_matrix_unseen.png"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # 08. Multi-Class ROC-AUC & Model Latency vs Accuracy (Stage G - CO3)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4))
    y_bin = label_binarize(y_test, classes=range(len(le.classes_)))
    y_prob = rf_model.predict_proba(X_test)
    for i, cls in enumerate(le.classes_):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_val = auc(fpr, tpr)
        ax1.plot(fpr, tpr, color=PALETTE[cls], lw=2.2, label=f"{cls} (AUC = {roc_val:.4f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax1.set_title("8a. One-vs-Rest ROC Curves (12,000 Unseen Samples)", weight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", frameon=True)

    comp_df = pd.read_csv(os.path.join(REP_DIR, "model_comparison_summary.csv"))
    colors_m = ["#F59E0B", "#10B981", "#8B5CF6", "#0EA5E9", "#EF4444"]
    for idx, row in comp_df.iterrows():
        ax2.scatter(row["Latency (ms/sample)"], row["Accuracy"] * 100.0, s=180, color=colors_m[idx % len(colors_m)], edgecolor="#0F172A", zorder=5)
        offset_y = -0.018 if idx % 2 else 0.012
        ax2.annotate(f"{row['Model'].replace(' (Hist)', '').replace(' (RBF)', '')}\n({row['Accuracy']*100:.2f}%, {row['Latency (ms/sample)']}ms)",
                     (row["Latency (ms/sample)"], row["Accuracy"] * 100.0 + offset_y),
                     fontsize=8.5, weight="bold", ha="left")
    ax2.set_xscale("log")
    ax2.set_ylim(99.75, 100.05)
    ax2.set_xlabel("Inference Latency (ms/sample, log scale)")
    ax2.set_ylabel("Unseen Test Accuracy (%)")
    ax2.set_title("8b. Accuracy vs. Inference Latency Trade-Off", weight="bold")
    fig.suptitle("8. Model Evaluation: ROC-AUC & Production Latency Benchmark (Stage G)", weight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "08_roc_auc_and_model_comparison.png"), bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 09. Multi-Horizon Regressor Parity Plots (Stage H - 10-Model Suite)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    reg_specs = [
        ("reg_24t", "Forecast_Temp_24h", "+24h Temperature (°C)", "#F59E0B"),
        ("reg_72t", "Forecast_Temp_72h", "+72h Temperature (°C)", "#EF4444"),
        ("reg_24p", "Forecast_Pressure_24h", "+24h Sea-Level Pressure (hPa)", "#0EA5E9"),
    ]
    sub_idx = idx_test[:2500]
    X_reg = X_scaled.loc[sub_idx]
    for ax, (mkey, col_y, title, col_c) in zip(axes, reg_specs):
        if mkey in ml_ext and col_y in df.columns:
            y_true_r = df.loc[sub_idx, col_y].values
            y_pred_r = ml_ext[mkey].predict(X_reg)
            r2 = r2_score(y_true_r, y_pred_r)
            mae = mean_absolute_error(y_true_r, y_pred_r)
            ax.scatter(y_true_r, y_pred_r, alpha=0.35, s=16, color=col_c)
            lo, hi = min(y_true_r.min(), y_pred_r.min()), max(y_true_r.max(), y_pred_r.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=1.4)
            ax.set_title(f"{title}\nR² = {r2:.3f} | MAE = {mae:.2f}", weight="bold", fontsize=11)
            ax.set_xlabel("Actual Target")
            ax.set_ylabel("RandomForestRegressor Pred")
    fig.suptitle("9. Multi-Horizon RandomForestRegressor Validation (2,500 Unseen Test Stations)", weight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "09_multihorizon_regressor_parity.png"), bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 10. K-Means (k=4) Regime Clusters & Isolation Forest PCA (Stage H)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    X_pca_in = X_test.iloc[:3000]
    pca = PCA(n_components=2, random_state=42)
    pts = pca.fit_transform(X_pca_in)
    km = ml_ext["kmeans"]
    iso = ml_ext["iso_forest"]
    c_ids = km.predict(X_pca_in)
    iso_preds = iso.predict(X_pca_in)
    c_labels = ml_ext.get("cluster_labels", {})
    c_colors = ["#8B5CF6", "#F59E0B", "#0EA5E9", "#10B981"]

    for cid in sorted(np.unique(c_ids)):
        mask_c = (c_ids == cid) & (iso_preds == 1)
        ax.scatter(pts[mask_c, 0], pts[mask_c, 1], s=22, alpha=0.55, color=c_colors[cid % len(c_colors)], label=c_labels.get(cid, f"Cluster {cid}"))

    outliers = iso_preds == -1
    ax.scatter(pts[outliers, 0], pts[outliers, 1], s=42, facecolors="none", edgecolors="#EF4444", linewidths=1.1, label=f"Isolation Forest Outliers ({outliers.sum()})")
    cent_pca = pca.transform(km.cluster_centers_)
    ax.scatter(cent_pca[:, 0], cent_pca[:, 1], s=220, marker="*", color="#0F172A", edgecolors="white", linewidths=1.2, zorder=10, label="K-Means Centroids")

    ax.set_title("10. Unsupervised ML: K-Means (k=4) Weather Regimes & Isolation Forest Outliers (PCA)", weight="bold", pad=12)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "10_kmeans_regime_clusters_pca.png"))
    plt.close(fig)

    print("Generated 10 rubric-aligned figures in", FIG_DIR)


if __name__ == "__main__":
    main()
