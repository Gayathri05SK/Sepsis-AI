"""
preprocess.py
Reads the raw PhysioNet Sepsis Dataset (CSV or Excel),
performs full cleaning, and splits into three clinic-specific CSVs.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.utils import resample

# File paths
RAW_PATH = os.path.join(os.path.dirname(__file__), "Sepsis.xlsx")
OUT_DIR = os.path.dirname(__file__)

# Columns
VITAL_COLS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
LAB_COLS = ["WBC", "Glucose", "Potassium", "Hgb", "Hct",
            "Creatinine", "BUN"]
META_COLS = ["Age", "Gender", "ICULOS", "HospAdmTime"]
LABEL_COL = "SepsisLabel"


# ─── Helper: Aggregate per patient ────────────────────────────────
def _agg_patient(grp: pd.DataFrame) -> pd.Series:
    row = {}

    # Vitals
    for col in VITAL_COLS:
        if col in grp.columns:
            vals = grp[col].dropna()
            row[f"{col}_last"] = vals.iloc[-1] if len(vals) else np.nan
            row[f"{col}_mean"] = vals.mean() if len(vals) else np.nan
            row[f"{col}_max"] = vals.max() if len(vals) else np.nan

    # Labs
    for col in LAB_COLS:
        if col in grp.columns:
            vals = grp[col].dropna()
            row[f"{col}_last"] = vals.iloc[-1] if len(vals) else np.nan
            row[f"{col}_mean"] = vals.mean() if len(vals) else np.nan

    # Meta
    for col in META_COLS:
        if col in grp.columns:
            row[col] = grp[col].iloc[0]

    # Label
    row[LABEL_COL] = int(grp[LABEL_COL].max()) if LABEL_COL in grp.columns else 0

    return pd.Series(row)


# ─── Helper: Balance dataset ──────────────────────────────────────
def _balance(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    if df.empty:
        return df

    maj = df[df[LABEL_COL] == 0]
    mn = df[df[LABEL_COL] == 1]

    if len(mn) == 0:
        return df  # nothing to balance

    target = max(int(len(maj) * 0.30), len(mn))
    mn_up = resample(mn, replace=True, n_samples=target, random_state=seed)

    return pd.concat([maj, mn_up]).sample(frac=1, random_state=seed).reset_index(drop=True)


# ─── Main Function ────────────────────────────────────────────────
def run(raw_path: str = RAW_PATH, out_dir: str = OUT_DIR) -> dict:
    print("=" * 60)
    print("SepsisFed — Data Preprocessing Pipeline")
    print("=" * 60)

    # 1. Load data
    print(f"\n[1/5] Loading {raw_path} ...")

    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"File not found: {raw_path}")

    if raw_path.endswith(".csv"):
        df = pd.read_csv(raw_path)
    elif raw_path.endswith(".xlsx") or raw_path.endswith(".xls"):
        df = pd.read_excel(raw_path)
    else:
        raise ValueError("Unsupported file format. Use CSV or Excel.")

    print(f"      Raw shape: {df.shape}")

    if "Patient_ID" not in df.columns:
        raise ValueError("Column 'Patient_ID' not found in dataset!")

    # 2. Aggregate per patient
    print("[2/5] Aggregating hourly rows → patient level...")
    patient_df = df.groupby("Patient_ID").apply(_agg_patient).reset_index()

    print(f"      Patients: {len(patient_df)}")
    print(f"      Sepsis cases: {patient_df[LABEL_COL].sum()}")

    # 3. Drop high-null columns
    print("[3/5] Dropping columns with >60% missing values...")
    null_pct = patient_df.isnull().mean()
    drop_cols = null_pct[null_pct > 0.60].index.tolist()

    drop_cols = [c for c in drop_cols if c not in (LABEL_COL, "Patient_ID")]
    patient_df.drop(columns=drop_cols, inplace=True, errors="ignore")

    print(f"      Dropped columns: {drop_cols}")

    # 4. Median imputation
    print("[4/5] Filling missing values (median)...")
    feat_cols = [c for c in patient_df.columns if c not in ("Patient_ID", LABEL_COL)]

    medians = patient_df[feat_cols].median(numeric_only=True)
    patient_df[feat_cols] = patient_df[feat_cols].fillna(medians)

    print(f"      Features: {len(feat_cols)} columns")

    # 5. Split datasets
    print("[5/5] Splitting into clinic datasets...")

    clinic_a = patient_df[patient_df["Age"] >= 65].copy()
    clinic_b = patient_df[(patient_df["Age"] >= 40) & (patient_df["Age"] < 65)].copy()
    clinic_c = patient_df[patient_df["Age"] < 40].copy()

    # Balance
    clinic_a = _balance(clinic_a, seed=1)
    clinic_b = _balance(clinic_b, seed=2)
    clinic_c = _balance(clinic_c, seed=3)

    # Save outputs
    stats = {}
    for name, cdf in [("clinic_a", clinic_a),
                      ("clinic_b", clinic_b),
                      ("clinic_c", clinic_c)]:

        path = os.path.join(out_dir, f"{name}.csv")
        cdf.to_csv(path, index=False)

        rate = cdf[LABEL_COL].mean() if not cdf.empty else 0
        stats[name] = {"rows": len(cdf), "sepsis_rate": rate, "path": path}

        print(f"      {name}: {len(cdf)} rows | sepsis rate: {rate:.2%}")

    print("\n✅ Preprocessing completed successfully!")
    return stats


# ─── Run Script ───────────────────────────────────────────────────
if __name__ == "__main__":
    run()