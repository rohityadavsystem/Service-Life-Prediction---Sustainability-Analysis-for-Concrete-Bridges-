"""
=============================================================
STEP 2 — Train ML Models for Service Life Prediction (Obj. 2)
=============================================================
Trains and compares:
  1. Random Forest Regressor
  2. XGBoost Regressor
  3. Gradient Boosting Regressor

Outputs:
  - Best model saved to models/best_model.pkl
  - Feature importance plot → outputs/feature_importance.png
  - SHAP summary plot       → outputs/shap_summary.png
  - Model metrics report    → outputs/model_report.txt

Run: python3 2_train_ml_model.py
"""

import sqlite3, pickle, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import shap

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ── Load data ───────────────────────────────────────────────────────
conn = sqlite3.connect("data/bridges.db")
df   = pd.read_sql("SELECT * FROM bridges", conn)
conn.close()

print(f"Loaded {len(df)} bridge records from SQLite database.")

# ── Feature engineering ─────────────────────────────────────────────
CATEGORICAL = ["cement_type", "scm_type", "exposure_class",
               "location_type", "maintenance_strategy"]
NUMERIC     = ["scm_percentage", "wc_ratio", "compressive_strength_mpa",
               "cover_depth_mm", "avg_temp_celsius", "avg_rh_percent",
               "freeze_thaw_cycles_pa", "traffic_volume_AADT",
               "span_length_m", "inspection_interval_yr"]
TARGET      = "service_life_years"

# Encode categorical features
le_dict = {}
df_enc  = df.copy()
for col in CATEGORICAL:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df[col])
    le_dict[col] = le

FEATURES = NUMERIC + CATEGORICAL
X = df_enc[FEATURES]
y = df_enc[TARGET]

# Save encoders for inference
with open("models/label_encoders.pkl", "wb") as f:
    pickle.dump(le_dict, f)
with open("models/feature_names.pkl", "wb") as f:
    pickle.dump(FEATURES, f)

# ── Train / test split ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42)

print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

# ── Define models ───────────────────────────────────────────────────
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200, max_depth=12,
        min_samples_leaf=3, random_state=42, n_jobs=-1),
    "XGBoost": XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=0),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=42),
}

kf      = KFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print("\n" + "="*60)
print(f"{'Model':<22} {'CV-R²':>8} {'MAE':>8} {'RMSE':>8} {'R²':>8}")
print("="*60)

for name, model in models.items():
    # 5-fold CV on train set
    cv_scores = cross_val_score(model, X_train, y_train,
                                cv=kf, scoring="r2", n_jobs=-1)
    # Fit on full train, evaluate on test
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)

    results[name] = {
        "model": model, "cv_r2": cv_scores.mean(),
        "mae": mae, "rmse": rmse, "r2": r2, "preds": preds
    }
    print(f"{name:<22} {cv_scores.mean():>8.4f} {mae:>8.2f} {rmse:>8.2f} {r2:>8.4f}")

print("="*60)

# ── Select best model ───────────────────────────────────────────────
best_name  = max(results, key=lambda k: results[k]["r2"])
best_info  = results[best_name]
best_model = best_info["model"]
print(f"\n🏆 Best model: {best_name}  (R² = {best_info['r2']:.4f})")

with open("models/best_model.pkl", "wb") as f:
    pickle.dump({"model": best_model, "name": best_name}, f)
print("   Saved → models/best_model.pkl")

# ── Feature importance plot ─────────────────────────────────────────
importances = best_model.feature_importances_
fi_df = pd.DataFrame({"Feature": FEATURES, "Importance": importances})
fi_df = fi_df.sort_values("Importance", ascending=True)

fig, ax = plt.subplots(figsize=(9, 7))
colors = ["#2E86AB" if i < 10 else "#E84855" for i in range(len(fi_df))]
ax.barh(fi_df["Feature"], fi_df["Importance"], color=colors[::-1])
ax.set_xlabel("Feature Importance (Gini / Gain)", fontsize=12)
ax.set_title(f"Feature Importance — {best_name}", fontsize=14, fontweight="bold")
ax.axvline(x=0.05, color="gray", linestyle="--", alpha=0.5, label="5% threshold")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=150)
plt.close()
print("   Saved → outputs/feature_importance.png")

# ── SHAP explanation ────────────────────────────────────────────────
print("\nComputing SHAP values (this may take ~30 sec)...")
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)

fig, ax = plt.subplots(figsize=(10, 7))
shap.summary_plot(shap_values, X_test, feature_names=FEATURES,
                  show=False, plot_size=(10, 7))
plt.title(f"SHAP Summary — {best_name}", fontsize=14, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig("outputs/shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved → outputs/shap_summary.png")

# ── Actual vs Predicted plot ────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, (name, info) in zip(axes, results.items()):
    ax.scatter(y_test, info["preds"], alpha=0.5, s=20,
               color="#2E86AB", edgecolors="none")
    lim = [y_test.min(), y_test.max()]
    ax.plot(lim, lim, "r--", lw=1.5, label="Perfect fit")
    ax.set_xlabel("Actual Service Life (yr)")
    ax.set_ylabel("Predicted Service Life (yr)")
    ax.set_title(f"{name}\nR²={info['r2']:.3f}  MAE={info['mae']:.1f} yr")
    ax.legend(fontsize=8)
plt.suptitle("Actual vs Predicted — All Models", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted.png", dpi=150)
plt.close()
print("   Saved → outputs/actual_vs_predicted.png")

# ── Write text report ───────────────────────────────────────────────
report_lines = [
    "=" * 60,
    "  ML SERVICE LIFE PREDICTION — MODEL REPORT",
    "=" * 60,
    f"  Dataset size : {len(df)} bridges",
    f"  Train / Test : {len(X_train)} / {len(X_test)}",
    f"  CV folds     : 5-fold KFold",
    "",
    "  MODEL COMPARISON",
    "-" * 60,
    f"{'Model':<22} {'CV-R²':>8} {'MAE(yr)':>9} {'RMSE(yr)':>9} {'R²':>8}",
    "-" * 60,
]
for name, info in results.items():
    star = " ← BEST" if name == best_name else ""
    report_lines.append(
        f"{name:<22} {info['cv_r2']:>8.4f} {info['mae']:>9.2f} "
        f"{info['rmse']:>9.2f} {info['r2']:>8.4f}{star}")
report_lines += [
    "-" * 60,
    "",
    "  TOP 5 FEATURES (by importance)",
    "-" * 60,
]
top5 = fi_df.nlargest(5, "Importance")
for _, row in top5.iterrows():
    report_lines.append(f"  {row['Feature']:<30} {row['Importance']:.4f}")
report_lines += ["", "=" * 60]

report = "\n".join(report_lines)
print("\n" + report)

with open("outputs/model_report.txt", "w") as f:
    f.write(report)
print("\n   Saved → outputs/model_report.txt")
print("\n✅ Step 2 complete. Run 3_lca_lcc_integration.py next.")
