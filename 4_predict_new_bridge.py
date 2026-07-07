"""
=============================================================
STEP 4 — Predict Service Life + LCA + LCC for a New Bridge
=============================================================
Interactive CLI: enter your own bridge design parameters and
instantly get ML-predicted service life + LCA & LCC results.

Run: python3 4_predict_new_bridge.py
"""

import pickle, os
import numpy as np
import pandas as pd

# ── Load model ──────────────────────────────────────────────────────
with open("models/best_model.pkl", "rb") as f:
    bundle = pickle.load(f)
model      = bundle["model"]
model_name = bundle["name"]

with open("models/label_encoders.pkl", "rb") as f:
    le_dict = pickle.load(f)
with open("models/feature_names.pkl", "rb") as f:
    FEATURES = pickle.load(f)

CATEGORICAL = ["cement_type", "scm_type", "exposure_class",
               "location_type", "maintenance_strategy"]

VALID = {
    "cement_type"         : ["CEM I", "CEM II/A-V", "CEM III/A", "CEM IV/B"],
    "scm_type"            : ["None", "Fly Ash", "GGBS", "Silica Fume", "Metakaolin"],
    "exposure_class"      : ["XC1","XC2","XC3","XC4","XD1","XD2","XS1","XS3"],
    "location_type"       : ["Coastal","Urban","Rural","Industrial","Alpine"],
    "maintenance_strategy": ["None","Reactive","Preventive","Scheduled"],
}


def ask(prompt, valid=None, cast=float, default=None):
    """Prompt user, validate, and return cast value."""
    while True:
        hint = f" [{'/'.join(valid)}]" if valid else (f" (default={default})" if default else "")
        raw  = input(f"  {prompt}{hint}: ").strip()
        if raw == "" and default is not None:
            return default
        if valid:
            # case-insensitive match
            match = next((v for v in valid if v.lower() == raw.lower()), None)
            if match:
                return match
            print(f"    ⚠  Please choose from: {', '.join(valid)}")
        else:
            try:
                return cast(raw)
            except ValueError:
                print(f"    ⚠  Enter a valid number.")


def encode_predict(design):
    row = design.copy()
    for col in CATEGORICAL:
        row[col] = le_dict[col].transform([row[col]])[0]
    return pd.DataFrame([row])[FEATURES]


def predict_sl(design):
    return round(float(np.clip(model.predict(encode_predict(design))[0], 10, 150)), 1)


def lca(design, sl):
    cem_ef = {"CEM I": 850, "CEM II/A-V": 680, "CEM III/A": 450, "CEM IV/B": 400}
    scm_ef = {"None": 0, "Fly Ash": 30, "GGBS": 52, "Silica Fume": 14, "Metakaolin": 350}
    vol, den  = 0.3, 2400
    cc = 350 * (1 - design["scm_percentage"] / 100)
    sc = 350 * (design["scm_percentage"] / 100)
    emb = ((cc * vol * cem_ef[design["cement_type"]])/1000 +
           (sc * vol * scm_ef[design["scm_type"]])/1000) * den
    mc  = {"None":5,"Reactive":10,"Preventive":8,"Scheduled":7}[design["maintenance_strategy"]]
    total = emb + mc * (sl / 25)
    return {"embodied_co2": round(emb,1), "maint_co2": round(mc*(sl/25),1),
            "total_co2": round(total,1), "gwp_annual": round(total/sl,4)}


def lcc(design, sl, r=0.035):
    sf   = 1 + 0.01 * (design["compressive_strength_mpa"] - 30)
    init = 800 * sf * (1 + 0.1 * design["scm_percentage"] / 100)
    ivl  = {"None":50,"Reactive":25,"Preventive":15,"Scheduled":10}[design["maintenance_strategy"]]
    ce   = {"None":0,"Reactive":200,"Preventive":80,"Scheduled":60}[design["maintenance_strategy"]]
    pvm  = sum(ce/((1+r)**t) for t in range(ivl, int(sl), ivl))
    eol  = 150/((1+r)**sl)
    return {"initial": round(init,0), "pv_maint": round(pvm,0),
            "pv_eol": round(eol,0), "npv": round(init+pvm+eol,0)}


# ── Main interactive loop ───────────────────────────────────────────
print("\n" + "=" * 60)
print("  BRIDGE SERVICE LIFE + LCA + LCC PREDICTOR")
print(f"  Model: {model_name}")
print("=" * 60)
print("  Enter your bridge design parameters (press Enter for defaults)\n")

while True:
    design = {
        "cement_type"             : ask("Cement type",         VALID["cement_type"],         str, "CEM I"),
        "scm_type"                : ask("SCM type",            VALID["scm_type"],             str, "None"),
        "scm_percentage"          : ask("SCM % (0–50)",        cast=int,  default=0),
        "wc_ratio"                : ask("w/c ratio (0.30–0.60)",cast=float,default=0.50),
        "compressive_strength_mpa": ask("Compressive strength (MPa)", cast=int, default=35),
        "cover_depth_mm"          : ask("Cover depth (mm)",    cast=int,  default=40),
        "exposure_class"          : ask("Exposure class",      VALID["exposure_class"],       str, "XC3"),
        "location_type"           : ask("Location type",       VALID["location_type"],        str, "Urban"),
        "avg_temp_celsius"        : ask("Avg temperature (°C)",cast=float,default=12),
        "avg_rh_percent"          : ask("Avg RH (%)",          cast=int,  default=70),
        "freeze_thaw_cycles_pa"   : ask("Freeze-thaw cycles/yr",cast=int, default=20),
        "traffic_volume_AADT"     : ask("Traffic AADT",        cast=int,  default=15000),
        "span_length_m"           : ask("Span length (m)",     cast=float,default=40),
        "inspection_interval_yr"  : ask("Inspection interval (yr)",cast=int,default=5),
        "maintenance_strategy"    : ask("Maintenance strategy",VALID["maintenance_strategy"], str, "Reactive"),
    }

    sl = predict_sl(design)
    L  = lca(design, sl)
    C  = lcc(design, sl)

    print("\n" + "─" * 60)
    print(f"  ✅ ML PREDICTION RESULTS")
    print("─" * 60)
    print(f"  Predicted Service Life : {sl:.0f} years")
    print()
    print("  LCA (Global Warming Potential):")
    print(f"    Embodied CO₂          : {L['embodied_co2']:>8.1f} kg CO₂ / m²")
    print(f"    Maintenance CO₂       : {L['maint_co2']:>8.1f} kg CO₂ / m²")
    print(f"    Total CO₂             : {L['total_co2']:>8.1f} kg CO₂ / m²")
    print(f"    Annual GWP            : {L['gwp_annual']:>8.4f} kg CO₂-eq / m² / yr")
    print()
    print("  LCC (Net Present Value, 3.5% discount rate):")
    print(f"    Initial construction  : £{C['initial']:>8,.0f} / m²")
    print(f"    PV of maintenance     : £{C['pv_maint']:>8,.0f} / m²")
    print(f"    PV of end-of-life     : £{C['pv_eol']:>8,.0f} / m²")
    print(f"    Total NPV             : £{C['npv']:>8,.0f} / m²")
    print("─" * 60)

    again = input("\n  Analyse another design? (y/n): ").strip().lower()
    if again != "y":
        print("\nGoodbye! Results above are per m² of bridge deck area.")
        break
