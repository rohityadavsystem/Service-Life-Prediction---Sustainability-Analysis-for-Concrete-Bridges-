"""
=============================================================
STEP 1 — Generate Realistic Bridge Database (SQLite)
=============================================================
Creates ~500 synthetic concrete bridge records with:
  - Material composition (w/c ratio, SCM %, cement type)
  - Exposure & environment conditions
  - Maintenance history
  - Calculated service life (physics-informed formula)
  - LCA & LCC baseline values

Run: python3 1_generate_database.py
Output: data/bridges.db
"""

import sqlite3
import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 500  # number of bridge records

# ── Exposure class mapping ──────────────────────────────────────────
EXPOSURE_CLASSES = {
    "XC1": {"corr_factor": 0.90, "desc": "Dry or permanently wet"},
    "XC2": {"corr_factor": 0.80, "desc": "Wet, rarely dry"},
    "XC3": {"corr_factor": 0.70, "desc": "Moderate humidity"},
    "XC4": {"corr_factor": 0.60, "desc": "Cyclic wet and dry"},
    "XD1": {"corr_factor": 0.50, "desc": "Moderate chloride (airborne)"},
    "XD2": {"corr_factor": 0.40, "desc": "Wet, chloride"},
    "XS1": {"corr_factor": 0.35, "desc": "Airborne sea salt"},
    "XS3": {"corr_factor": 0.25, "desc": "Tidal / splash zone"},
}

CEMENT_TYPES = ["CEM I", "CEM II/A-V", "CEM III/A", "CEM IV/B"]
SCM_TYPES    = ["None", "Fly Ash", "GGBS", "Silica Fume", "Metakaolin"]
MAINTENANCE  = ["None", "Reactive", "Preventive", "Scheduled"]
LOCATIONS    = ["Coastal", "Urban", "Rural", "Industrial", "Alpine"]

exposure_keys = list(EXPOSURE_CLASSES.keys())


def simulate_service_life(row):
    """
    Physics-informed service life model based on:
      - Fick's 2nd Law (chloride / carbonation diffusion)
      - SCM durability benefits
      - Maintenance reduction of degradation
      - Cover depth as critical protection variable
    Returns service life in years.
    """
    base = 100.0

    # w/c ratio: higher → shorter life (exponential decay)
    wc_penalty   = np.exp(2.5 * (row["wc_ratio"] - 0.40))

    # cover depth: more cover → longer life
    cover_bonus  = (row["cover_depth_mm"] / 40.0) ** 1.3

    # SCM benefit factors (from literature)
    scm_factors  = {"None": 1.00, "Fly Ash": 1.20, "GGBS": 1.35,
                    "Silica Fume": 1.25, "Metakaolin": 1.18}
    scm_bonus    = scm_factors[row["scm_type"]]

    # SCM dosage synergy (more SCM up to ~40 % is beneficial)
    dosage_bonus = 1 + 0.005 * min(row["scm_percentage"], 40)

    # Exposure severity
    exp_factor   = EXPOSURE_CLASSES[row["exposure_class"]]["corr_factor"]

    # Maintenance effectiveness
    maint_factors = {"None": 0.85, "Reactive": 1.00,
                     "Preventive": 1.20, "Scheduled": 1.35}
    maint_bonus  = maint_factors[row["maintenance_strategy"]]

    # Compressive strength benefit (MPa → small bonus)
    strength_bonus = 1 + 0.003 * (row["compressive_strength_mpa"] - 30)

    # Temperature / humidity correction
    temp_penalty  = 1 - 0.005 * max(0, row["avg_temp_celsius"] - 15)
    rh_factor     = 1 + 0.002 * (row["avg_rh_percent"] - 65)

    sl = (base / wc_penalty) * cover_bonus * scm_bonus * dosage_bonus \
         * exp_factor * maint_bonus * strength_bonus * temp_penalty * rh_factor

    # Add realistic noise ±10 %
    sl *= np.random.uniform(0.90, 1.10)
    return round(np.clip(sl, 15, 150), 1)


def compute_lca(row, service_life):
    """
    Simplified LCA — Global Warming Potential (kg CO2-eq / m² / year).
    Embodied CO2 amortised over service life + maintenance emissions.
    """
    # Cement emission factors (kg CO2 / tonne)
    cement_ef = {"CEM I": 850, "CEM II/A-V": 680,
                 "CEM III/A": 450, "CEM IV/B": 400}
    # Concrete volume proxy: 0.3 m³/m² deck area
    vol          = 0.3
    density      = 2400  # kg/m³
    cement_cont  = 350 * (1 - row["scm_percentage"] / 100)  # kg/m³
    scm_cont     = 350 * (row["scm_percentage"] / 100)

    # Clinker CO2
    clinker_co2  = (cement_cont * vol * cement_ef[row["cement_type"]]) / 1000
    # SCM CO2 (fly ash ~30, GGBS ~52, SF ~14 kg CO2/t)
    scm_ef = {"None": 0, "Fly Ash": 30, "GGBS": 52,
              "Silica Fume": 14, "Metakaolin": 350}
    scm_co2 = (scm_cont * vol * scm_ef[row["scm_type"]]) / 1000

    embodied     = (clinker_co2 + scm_co2) * density  # kg CO2 / m²
    maintenance_co2 = {"None": 5, "Reactive": 10,
                       "Preventive": 8, "Scheduled": 7}
    total_co2    = embodied + maintenance_co2[row["maintenance_strategy"]] * (service_life / 25)
    return round(total_co2 / service_life, 3)  # kg CO2-eq / m² / year


def compute_lcc(row, service_life):
    """
    Simplified LCC — Net Present Value (£/m²) over service life.
    Includes: initial construction, periodic maintenance, end-of-life.
    Discount rate = 3.5 % (UK Treasury Green Book).
    """
    r            = 0.035
    area         = 1.0   # per m²

    # Initial cost proxy (£/m²)
    strength_factor = 1 + 0.01 * (row["compressive_strength_mpa"] - 30)
    initial      = 800 * strength_factor * (1 + 0.1 * row["scm_percentage"] / 100)

    # Maintenance costs (£/m²/interval)
    maint_interval = {"None": 50, "Reactive": 25,
                      "Preventive": 15, "Scheduled": 10}  # years between events
    maint_cost_event = {"None": 0, "Reactive": 200,
                        "Preventive": 80, "Scheduled": 60}
    interval     = maint_interval[row["maintenance_strategy"]]
    cost_event   = maint_cost_event[row["maintenance_strategy"]]

    pv_maint = 0.0
    t = interval
    while t < service_life:
        pv_maint += cost_event / ((1 + r) ** t)
        t += interval

    # End-of-life / demolition (£/m²)
    eol_cost     = 150 / ((1 + r) ** service_life)

    npv = initial + pv_maint + eol_cost
    return round(npv, 2)


# ── Generate records ────────────────────────────────────────────────
records = []
for i in range(N):
    exp_key = np.random.choice(exposure_keys)

    row = {
        "bridge_id"            : f"BR-{i+1:04d}",
        "cement_type"          : np.random.choice(CEMENT_TYPES),
        "scm_type"             : np.random.choice(SCM_TYPES),
        "scm_percentage"       : int(np.random.choice([0, 10, 20, 30, 40, 50],
                                     p=[0.15, 0.15, 0.25, 0.25, 0.15, 0.05])),
        "wc_ratio"             : round(np.random.uniform(0.30, 0.60), 2),
        "compressive_strength_mpa": int(np.random.uniform(25, 70)),
        "cover_depth_mm"       : int(np.random.uniform(25, 75)),
        "exposure_class"       : exp_key,
        "location_type"        : np.random.choice(LOCATIONS),
        "avg_temp_celsius"     : round(np.random.uniform(5, 30), 1),
        "avg_rh_percent"       : int(np.random.uniform(50, 90)),
        "freeze_thaw_cycles_pa": int(np.random.uniform(0, 80)),
        "traffic_volume_AADT"  : int(np.random.uniform(1000, 50000)),
        "span_length_m"        : round(np.random.uniform(10, 120), 1),
        "deck_area_m2"         : round(np.random.uniform(200, 5000), 0),
        "year_built"           : int(np.random.uniform(1970, 2020)),
        "maintenance_strategy" : np.random.choice(MAINTENANCE),
        "inspection_interval_yr": int(np.random.choice([2, 5, 10])),
    }

    sl   = simulate_service_life(row)
    lca  = compute_lca(row, sl)
    lcc  = compute_lcc(row, sl)

    row["service_life_years"] = sl
    row["lca_gwp_kg_co2_m2_yr"] = lca
    row["lcc_npv_gbp_m2"]    = lcc
    records.append(row)

df = pd.DataFrame(records)

# ── Save to SQLite ──────────────────────────────────────────────────
os.makedirs("data", exist_ok=True)
conn = sqlite3.connect("data/bridges.db")

df.to_sql("bridges", conn, if_exists="replace", index=False)

# Create a summary view
conn.execute("""
CREATE VIEW IF NOT EXISTS bridge_summary AS
SELECT
    exposure_class,
    cement_type,
    scm_type,
    maintenance_strategy,
    ROUND(AVG(service_life_years),1)     AS avg_service_life,
    ROUND(AVG(lca_gwp_kg_co2_m2_yr),3)  AS avg_lca_gwp,
    ROUND(AVG(lcc_npv_gbp_m2),0)        AS avg_lcc_npv,
    COUNT(*)                             AS n_bridges
FROM bridges
GROUP BY exposure_class, cement_type, scm_type, maintenance_strategy
""")
conn.commit()
conn.close()

print(f"✅ Database created: data/bridges.db")
print(f"   {N} bridge records across {len(exposure_keys)} exposure classes")
print(f"\nSample statistics:")
print(df[["service_life_years","lca_gwp_kg_co2_m2_yr","lcc_npv_gbp_m2"]].describe().round(2))
