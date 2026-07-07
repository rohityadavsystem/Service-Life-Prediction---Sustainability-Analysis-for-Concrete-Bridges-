"""
=============================================================
STEP 3 — Integrate ML Predictions into LCA & LCC (Obj. 3)
=============================================================
Uses the trained ML model to predict service life for any
new bridge design, then computes:
  - LCA: Global Warming Potential (kg CO2-eq / m² / year)
  - LCC: Net Present Value (£ / m²)
  - Sensitivity analysis across key variables
  - Pareto-optimal design frontier (GWP vs Cost)

Outputs:
  - outputs/lca_lcc_comparison.png
  - outputs/sensitivity_analysis.png
  - outputs/pareto_frontier.png
  - outputs/integrated_results.csv

Run: python3 3_lca_lcc_integration.py
"""

import pickle, sqlite3, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)

# ── Load model & encoders ───────────────────────────────────────────
with open("models/best_model.pkl", "rb") as f:
    bundle = pickle.load(f)
model      = bundle["model"]
model_name = bundle["name"]

with open("models/label_encoders.pkl", "rb") as f:
    le_dict = pickle.load(f)
with open("models/feature_names.pkl", "rb") as f:
    FEATURES = pickle.load(f)

print(f"Loaded model: {model_name}")

# ── Helper: encode a design dict for prediction ─────────────────────
CATEGORICAL = ["cement_type", "scm_type", "exposure_class",
               "location_type", "maintenance_strategy"]

def encode_design(design: dict) -> pd.DataFrame:
    row = design.copy()
    for col in CATEGORICAL:
        row[col] = le_dict[col].transform([row[col]])[0]
    return pd.DataFrame([row])[FEATURES]


def predict_service_life(design: dict) -> float:
    X  = encode_design(design)
    sl = float(model.predict(X)[0])
    return round(np.clip(sl, 10, 150), 1)


# ── LCA function ────────────────────────────────────────────────────
def compute_lca(design: dict, service_life: float) -> dict:
    cement_ef = {"CEM I": 850, "CEM II/A-V": 680, "CEM III/A": 450, "CEM IV/B": 400}
    scm_ef    = {"None": 0, "Fly Ash": 30, "GGBS": 52,
                 "Silica Fume": 14, "Metakaolin": 350}

    vol, density = 0.3, 2400
    cement_cont  = 350 * (1 - design["scm_percentage"] / 100)
    scm_cont     = 350 * (design["scm_percentage"] / 100)

    clinker_co2 = (cement_cont * vol * cement_ef[design["cement_type"]]) / 1000
    scm_co2     = (scm_cont * vol * scm_ef[design["scm_type"]]) / 1000
    embodied    = (clinker_co2 + scm_co2) * density

    maint_co2   = {"None": 5, "Reactive": 10, "Preventive": 8, "Scheduled": 7}
    total_co2   = embodied + maint_co2[design["maintenance_strategy"]] * (service_life / 25)

    gwp_annual  = total_co2 / service_life
    return {
        "embodied_co2_kg_m2"    : round(embodied, 2),
        "maintenance_co2_kg_m2" : round(maint_co2[design["maintenance_strategy"]] * (service_life/25), 2),
        "total_co2_kg_m2"       : round(total_co2, 2),
        "gwp_annual_kg_co2_m2_yr": round(gwp_annual, 4),
    }


# ── LCC function ────────────────────────────────────────────────────
def compute_lcc(design: dict, service_life: float, discount_rate: float = 0.035) -> dict:
    r = discount_rate
    strength_factor = 1 + 0.01 * (design["compressive_strength_mpa"] - 30)
    initial = 800 * strength_factor * (1 + 0.1 * design["scm_percentage"] / 100)

    maint_interval = {"None": 50, "Reactive": 25, "Preventive": 15, "Scheduled": 10}
    maint_cost_ev  = {"None": 0, "Reactive": 200, "Preventive": 80, "Scheduled": 60}

    interval   = maint_interval[design["maintenance_strategy"]]
    cost_event = maint_cost_ev[design["maintenance_strategy"]]

    pv_maint = sum(cost_event / ((1 + r) ** t)
                   for t in range(interval, int(service_life), interval))
    eol_cost = 150 / ((1 + r) ** service_life)
    npv      = initial + pv_maint + eol_cost

    return {
        "initial_cost_gbp_m2"   : round(initial, 2),
        "pv_maintenance_gbp_m2" : round(pv_maint, 2),
        "pv_eol_gbp_m2"         : round(eol_cost, 2),
        "total_npv_gbp_m2"      : round(npv, 2),
    }


# ── Define scenario designs to compare ─────────────────────────────
BASE = {
    "cement_type": "CEM I", "scm_type": "None", "scm_percentage": 0,
    "wc_ratio": 0.50, "compressive_strength_mpa": 35, "cover_depth_mm": 40,
    "exposure_class": "XC3", "location_type": "Urban",
    "avg_temp_celsius": 12, "avg_rh_percent": 70,
    "freeze_thaw_cycles_pa": 20, "traffic_volume_AADT": 15000,
    "span_length_m": 40, "inspection_interval_yr": 5,
    "maintenance_strategy": "Reactive",
}

SCENARIOS = {
    "Baseline (CEM I)": BASE,
    "Fly Ash 30%"      : {**BASE, "cement_type": "CEM II/A-V", "scm_type": "Fly Ash",
                           "scm_percentage": 30, "maintenance_strategy": "Preventive"},
    "GGBS 40%"         : {**BASE, "cement_type": "CEM III/A", "scm_type": "GGBS",
                           "scm_percentage": 40, "maintenance_strategy": "Preventive"},
    "Silica Fume 10%"  : {**BASE, "scm_type": "Silica Fume", "scm_percentage": 10,
                           "wc_ratio": 0.38, "compressive_strength_mpa": 55,
                           "maintenance_strategy": "Scheduled"},
    "Optimised Design" : {**BASE, "cement_type": "CEM III/A", "scm_type": "GGBS",
                           "scm_percentage": 40, "wc_ratio": 0.38,
                           "compressive_strength_mpa": 50, "cover_depth_mm": 60,
                           "maintenance_strategy": "Scheduled"},
}

print("\n" + "=" * 75)
print(f"{'Scenario':<22} {'SL (yr)':>8} {'GWP ann.':>10} {'Total CO₂':>10} {'NPV £/m²':>10}")
print(f"{'':22} {'':>8} {'kgCO₂/m²/y':>10} {'kg/m²':>10} {'':>10}")
print("=" * 75)

results = {}
for name, design in SCENARIOS.items():
    sl   = predict_service_life(design)
    lca  = compute_lca(design, sl)
    lcc  = compute_lcc(design, sl)
    results[name] = {"design": design, "sl": sl, "lca": lca, "lcc": lcc}
    print(f"{name:<22} {sl:>8.1f} {lca['gwp_annual_kg_co2_m2_yr']:>10.4f} "
          f"{lca['total_co2_kg_m2']:>10.1f} {lcc['total_npv_gbp_m2']:>10.0f}")

print("=" * 75)


# ── Plot 1: LCA vs LCC scenario comparison ──────────────────────────
names  = list(results.keys())
sl_vals  = [results[n]["sl"] for n in names]
gwp_vals = [results[n]["lca"]["gwp_annual_kg_co2_m2_yr"] for n in names]
npv_vals = [results[n]["lcc"]["total_npv_gbp_m2"] for n in names]

COLORS = ["#E84855", "#2E86AB", "#A23B72", "#F18F01", "#2D936C"]

fig = plt.figure(figsize=(15, 10))
gs  = GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.4)

ax1 = fig.add_subplot(gs[0, 0])
bars = ax1.bar(range(len(names)), sl_vals, color=COLORS)
ax1.set_xticks(range(len(names)))
ax1.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
ax1.set_ylabel("Service Life (years)")
ax1.set_title("Predicted Service Life", fontweight="bold")
for bar, v in zip(bars, sl_vals):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{v:.0f}", ha="center", va="bottom", fontsize=8)

ax2 = fig.add_subplot(gs[0, 1])
bars = ax2.bar(range(len(names)), gwp_vals, color=COLORS)
ax2.set_xticks(range(len(names)))
ax2.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
ax2.set_ylabel("kg CO₂-eq / m² / year")
ax2.set_title("Annual GWP (LCA)", fontweight="bold")
for bar, v in zip(bars, gwp_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0002,
             f"{v:.3f}", ha="center", va="bottom", fontsize=7)

ax3 = fig.add_subplot(gs[0, 2])
bars = ax3.bar(range(len(names)), npv_vals, color=COLORS)
ax3.set_xticks(range(len(names)))
ax3.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
ax3.set_ylabel("NPV (£ / m²)")
ax3.set_title("Lifecycle Cost — NPV (LCC)", fontweight="bold")
for bar, v in zip(bars, npv_vals):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
             f"£{v:,.0f}", ha="center", va="bottom", fontsize=7)

# Stacked LCA breakdown
ax4 = fig.add_subplot(gs[1, 0])
emb  = [results[n]["lca"]["embodied_co2_kg_m2"] for n in names]
mco2 = [results[n]["lca"]["maintenance_co2_kg_m2"] for n in names]
x = range(len(names))
ax4.bar(x, emb,  label="Embodied CO₂", color="#2E86AB")
ax4.bar(x, mco2, bottom=emb, label="Maintenance CO₂", color="#F18F01")
ax4.set_xticks(x)
ax4.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
ax4.set_ylabel("Total CO₂ (kg/m²)")
ax4.set_title("LCA Breakdown", fontweight="bold")
ax4.legend(fontsize=8)

# Stacked LCC breakdown
ax5 = fig.add_subplot(gs[1, 1])
init_c = [results[n]["lcc"]["initial_cost_gbp_m2"] for n in names]
maint  = [results[n]["lcc"]["pv_maintenance_gbp_m2"] for n in names]
eol    = [results[n]["lcc"]["pv_eol_gbp_m2"] for n in names]
ax5.bar(x, init_c,  label="Initial", color="#2E86AB")
ax5.bar(x, maint, bottom=init_c, label="PV Maintenance", color="#E84855")
ax5.bar(x, eol, bottom=[i+m for i,m in zip(init_c,maint)], label="PV End-of-Life", color="#A23B72")
ax5.set_xticks(x)
ax5.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
ax5.set_ylabel("NPV (£/m²)")
ax5.set_title("LCC Breakdown", fontweight="bold")
ax5.legend(fontsize=8)

# Scatter: GWP vs NPV
ax6 = fig.add_subplot(gs[1, 2])
for i, (n, c) in enumerate(zip(names, COLORS)):
    ax6.scatter(gwp_vals[i], npv_vals[i], color=c, s=120,
                zorder=5, label=n)
    ax6.annotate(n, (gwp_vals[i], npv_vals[i]),
                 textcoords="offset points", xytext=(5, 5), fontsize=7)
ax6.set_xlabel("Annual GWP (kg CO₂-eq/m²/yr)")
ax6.set_ylabel("NPV (£/m²)")
ax6.set_title("GWP vs Cost Trade-off", fontweight="bold")
ax6.legend(fontsize=6, loc="upper right")

plt.suptitle("LCA & LCC Integration with ML-Predicted Service Life",
             fontsize=14, fontweight="bold", y=1.01)
plt.savefig("outputs/lca_lcc_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n   Saved → outputs/lca_lcc_comparison.png")


# ── Sensitivity analysis: vary key parameters one at a time ─────────
print("\nRunning sensitivity analysis...")
SENS_PARAMS = {
    "wc_ratio"               : np.arange(0.30, 0.62, 0.02),
    "cover_depth_mm"         : np.arange(25, 80, 5),
    "scm_percentage"         : np.arange(0, 55, 5),
    "compressive_strength_mpa": np.arange(25, 75, 5),
}

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes = axes.flatten()
REF = dict(BASE)   # reference design

for ax, (param, values) in zip(axes, SENS_PARAMS.items()):
    sl_s, gwp_s, npv_s = [], [], []
    for v in values:
        d  = {**REF, param: v}
        sl = predict_service_life(d)
        lc = compute_lca(d, sl)
        lcc= compute_lcc(d, sl)
        sl_s.append(sl)
        gwp_s.append(lc["gwp_annual_kg_co2_m2_yr"])
        npv_s.append(lcc["total_npv_gbp_m2"])

    c1, c2, c3 = "#2E86AB", "#E84855", "#2D936C"
    l1 = ax.plot(values, sl_s,  color=c1, lw=2, marker="o", ms=4, label="Service Life (yr)")
    ax.set_ylabel("Service Life (years)", color=c1)
    ax.tick_params(axis="y", labelcolor=c1)

    ax2b = ax.twinx()
    ax2b.tick_params(axis="y", labelcolor=c2)
    ax2b.set_ylabel("Annual GWP (kg CO₂/m²/yr)", color=c2)
    l2 = ax2b.plot(values, gwp_s, color=c2, lw=2, linestyle="--", marker="s", ms=4,
                   label="GWP")

    lines  = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, fontsize=8, loc="upper right")
    param_label = param.replace("_", " ").title()
    ax.set_xlabel(param_label)
    ax.set_title(f"Sensitivity: {param_label}", fontweight="bold")
    ax.grid(alpha=0.3)

plt.suptitle("Sensitivity Analysis — Key Design Parameters",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/sensitivity_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved → outputs/sensitivity_analysis.png")


# ── Pareto frontier (GWP vs NPV) ────────────────────────────────────
print("Generating Pareto frontier (random design search)...")
np.random.seed(0)
EXPOSURE_OPTS   = ["XC3","XC4","XD1","XS1"]
SCM_TYPE_OPTS   = ["None","Fly Ash","GGBS","Silica Fume"]
CEMENT_OPTS     = ["CEM I","CEM II/A-V","CEM III/A"]
MAINT_OPTS      = ["Reactive","Preventive","Scheduled"]

pareto_records = []
for _ in range(300):
    st  = np.random.choice(SCM_TYPE_OPTS)
    pct = int(np.random.choice([0,10,20,30,40])) if st != "None" else 0
    d   = {
        "cement_type": np.random.choice(CEMENT_OPTS),
        "scm_type"   : st,
        "scm_percentage": pct,
        "wc_ratio"   : round(np.random.uniform(0.32, 0.58), 2),
        "compressive_strength_mpa": int(np.random.uniform(28, 65)),
        "cover_depth_mm": int(np.random.uniform(30, 70)),
        "exposure_class": np.random.choice(EXPOSURE_OPTS),
        "location_type" : "Urban",
        "avg_temp_celsius": 12, "avg_rh_percent": 70,
        "freeze_thaw_cycles_pa": 20,
        "traffic_volume_AADT": 15000,
        "span_length_m": 40, "inspection_interval_yr": 5,
        "maintenance_strategy": np.random.choice(MAINT_OPTS),
    }
    sl  = predict_service_life(d)
    gwp = compute_lca(d, sl)["gwp_annual_kg_co2_m2_yr"]
    npv = compute_lcc(d, sl)["total_npv_gbp_m2"]
    pareto_records.append({**d, "sl": sl, "gwp": gwp, "npv": npv})

pp = pd.DataFrame(pareto_records)

# Find Pareto-optimal points (min GWP and min NPV simultaneously)
def is_pareto(df):
    pareto = []
    for i, row in df.iterrows():
        dominated = False
        for j, other in df.iterrows():
            if i != j and other["gwp"] <= row["gwp"] and other["npv"] <= row["npv"]:
                dominated = True
                break
        pareto.append(not dominated)
    return pareto

pp["pareto"] = is_pareto(pp)
pareto_pts   = pp[pp["pareto"]].sort_values("gwp")

fig, ax = plt.subplots(figsize=(10, 7))
sc = ax.scatter(pp["gwp"], pp["npv"], c=pp["sl"],
                cmap="viridis", alpha=0.6, s=30, zorder=3)
ax.plot(pareto_pts["gwp"], pareto_pts["npv"],
        "r-o", lw=2.5, ms=8, zorder=5, label="Pareto Frontier")
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label("Predicted Service Life (years)")
ax.set_xlabel("Annual GWP (kg CO₂-eq / m² / year)", fontsize=12)
ax.set_ylabel("Lifecycle Cost NPV (£ / m²)", fontsize=12)
ax.set_title("Pareto Frontier: Environmental vs Economic Performance\n"
             "(ML-integrated LCA & LCC)", fontsize=13, fontweight="bold")
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/pareto_frontier.png", dpi=150)
plt.close()
print("   Saved → outputs/pareto_frontier.png")

# ── Save integrated results CSV ─────────────────────────────────────
rows = []
for name, r in results.items():
    row = {"scenario": name, "service_life_yr": r["sl"]}
    row.update(r["lca"])
    row.update(r["lcc"])
    rows.append(row)
pd.DataFrame(rows).to_csv("outputs/integrated_results.csv", index=False)
print("   Saved → outputs/integrated_results.csv")

print("\n✅ Step 3 complete. Run 4_predict_new_bridge.py to analyse your own design.")
