"""
backend/agents/clinic_b_agent.py
Clinic B — Adult Critical-Care ICU (Age 40–64)
ML backbone : XGBoost (gradient-boosted trees)
LLM         : Groq  llama-3.3-70b-versatile
"""

from __future__ import annotations
import os, json, pickle, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler
import requests

# XGBoost — fall back to GBM if not installed
try:
    from xgboost import XGBClassifier
    _USE_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    _USE_XGB = False

# ── constants ────────────────────────────────────────────────────────────────
CLINIC_NAME = "Clinic B"
SPECIALTY   = "Adult Critical-Care ICU (Age 40–64)"
GROQ_URL    = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL  = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are a critical-care AI sepsis triage agent for ADULT ICU
patients (age 40–64).  Apply SEPSIS-3 criteria strictly:

  SEPSIS       = suspected infection + SOFA ≥ 2  (2-point acute increase)
  SEPTIC SHOCK = sepsis + vasopressors needed + lactate > 2 mmol/L

qSOFA red-flags (≥2 = high risk for ICU admission):
  • Respiratory rate ≥ 22 /min
  • Altered mentation (GCS < 15)
  • Systolic BP ≤ 100 mmHg

Return ONLY valid JSON — no markdown, no extra text:
{
  "risk_score": <float 0.0–1.0>,
  "risk_level": "<LOW|MEDIUM|HIGH|CRITICAL>",
  "reasoning": "<SEPSIS-3 driven 2–3 sentence rationale>",
  "qsofa_score": <int 0–3>,
  "actions": ["<action1>", "<action2>", "<action3>"],
  "confidence": <float 0.0–1.0>
}"""


# ── agent class ──────────────────────────────────────────────────────────────
class ClinicBAgent:
    NAME      = CLINIC_NAME
    SPECIALTY = SPECIALTY

    def __init__(self, model_path: str = "models/clinic_b_xgb.pkl"):
        self.model_path   = model_path
        self.model        = None
        self.scaler       = None
        self.feature_cols: list[str] = []

    # ── training ─────────────────────────────────────────────────────────────
    def train(self, csv_path: str = "data/clinic_b.csv") -> float:
        df = pd.read_csv(csv_path)
        self.feature_cols = [c for c in df.columns
                             if c not in ("Patient_ID", "SepsisLabel")]
        X = df[self.feature_cols].values
        y = df["SepsisLabel"].values

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=42)

        self.scaler = StandardScaler()
        X_tr = self.scaler.fit_transform(X_tr)
        X_te = self.scaler.transform(X_te)

        ratio = float((y_tr == 0).sum()) / max((y_tr == 1).sum(), 1)
        if _USE_XGB:
            self.model = XGBClassifier(
                n_estimators=400, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=ratio, eval_metric="logloss",
                use_label_encoder=False, random_state=42, n_jobs=-1)
        else:
            from sklearn.ensemble import GradientBoostingClassifier
            self.model = GradientBoostingClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=5,
                subsample=0.8, random_state=42)

        self.model.fit(X_tr, y_tr)

        y_pred = self.model.predict(X_te)
        y_prob = self.model.predict_proba(X_te)[:, 1]
        acc    = accuracy_score(y_te, y_pred)
        auc    = roc_auc_score(y_te, y_prob)

        algo = "XGBoost" if _USE_XGB else "GradientBoosting"
        print(f"\n[{CLINIC_NAME}] {algo} trained")
        print(f"  Accuracy: {acc:.4f}  |  AUC-ROC: {auc:.4f}")
        print(classification_report(y_te, y_pred,
              target_names=["No Sepsis", "Sepsis"], digits=3))
        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler,
                         "features": self.feature_cols}, f)
        print(f"  Saved → {self.model_path}")
        return acc

    def load(self):
        with open(self.model_path, "rb") as f:
            d = pickle.load(f)
        self.model, self.scaler, self.feature_cols = (
            d["model"], d["scaler"], d["features"])

    # ── ML inference ─────────────────────────────────────────────────────────
    def _ml_predict(self, patient: dict) -> dict:
        X = np.array([[float(patient.get(c, 0) or 0) for c in self.feature_cols]])
        X_sc = self.scaler.transform(X)
        prob = float(self.model.predict_proba(X_sc)[0, 1])
        return {
            "ml_prob": round(prob, 4),
            "ml_pred": int(prob > 0.50),
            "ml_conf": round(float(max(self.model.predict_proba(X_sc)[0])), 4),
        }

    # ── qSOFA helper ─────────────────────────────────────────────────────────
    @staticmethod
    def _qsofa(patient: dict) -> int:
        score = 0
        if float(patient.get("Resp_last", 0) or 0) >= 22: score += 1
        if float(patient.get("SBP_last", 120) or 120) <= 100: score += 1
        return score   # GCS not available — max 2 from this data

    # ── LLM inference ────────────────────────────────────────────────────────
    def _llm_predict(self, patient: dict, ml: dict, symptoms_text: str = "", checkbox_symptoms: list = []) -> dict:
        q = self._qsofa(patient)
        prompt = f"""
Clinic B — ADULT ICU patient assessment:
  Age            : {patient.get('Age','?')}
  Heart Rate     : {patient.get('HR_last','?')} bpm
  Temperature    : {patient.get('Temp_last','?')} °C
  Systolic BP    : {patient.get('SBP_last','?')} mmHg
  SpO2           : {patient.get('O2Sat_last','?')} %
  Resp Rate      : {patient.get('Resp_last','?')} /min
  WBC            : {patient.get('WBC_last','?')} ×10³/µL
  qSOFA          : {q}/3 (partial)

Patient Symptoms (Reported):
  "{symptoms_text if symptoms_text else 'None provided'}"

Other Clinical Signs Observed:
  {', '.join(checkbox_symptoms) if checkbox_symptoms else 'None'}

ML pre-assessment (XGBoost):
  Sepsis probability : {ml['ml_prob']}
  Prediction         : {"Sepsis" if ml['ml_pred'] else "No Sepsis"}

Provide SEPSIS-3 triage assessment and return JSON only.
"""
        headers = {
            "Authorization": f"Bearer {os.environ.get('GROQ_API_KEY','')}",
            "Content-Type": "application/json",
        }
        body = {
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            "max_tokens": 512, "temperature": 0.1,
        }
        try:
            r = requests.post(GROQ_URL, headers=headers, json=body, timeout=30)
            r.raise_for_status()
            raw = r.json()["choices"][0]["message"]["content"].strip()
            raw = raw.split("```")[1].lstrip("json").strip() if "```" in raw else raw
            return json.loads(raw)
        except Exception as exc:
            return self._rule_fallback(patient, ml, q, str(exc))

    # ── fallback ─────────────────────────────────────────────────────────────
    @staticmethod
    def _rule_fallback(patient: dict, ml: dict, qsofa: int, reason: str) -> dict:
        score = ml["ml_prob"]
        sbp   = float(patient.get("SBP_last", 120) or 120)
        hr    = float(patient.get("HR_last", 80) or 80)
        rr    = float(patient.get("Resp_last", 16) or 16)
        if qsofa >= 2:    score = min(1.0, score + 0.20)
        if sbp < 90:      score = min(1.0, score + 0.15)
        if hr > 110:      score = min(1.0, score + 0.10)
        if rr >= 22:      score = min(1.0, score + 0.10)
        lvl = ("CRITICAL" if score > 0.75 else
               "HIGH"     if score > 0.50 else
               "MEDIUM"   if score > 0.30 else "LOW")
        return {
            "risk_score": round(score, 3), "risk_level": lvl,
            "qsofa_score": qsofa,
            "reasoning": f"[Rule-based — LLM unavailable: {reason[:80]}]",
            "actions": ["Sepsis-6 bundle", "Blood cultures ×2",
                        "IV fluid bolus 500 mL, reassess"],
            "confidence": 0.60,
        }

    # ── full predict ─────────────────────────────────────────────────────────
    def predict(self, patient: dict, symptoms_text: str = "", checkbox_symptoms: list = []) -> dict:
        ml  = self._ml_predict(patient)
        llm = self._llm_predict(patient, ml, symptoms_text, checkbox_symptoms)
        combo = round(0.35 * ml["ml_prob"]
                      + 0.65 * float(llm.get("risk_score", ml["ml_prob"])), 4)
        return {
            "clinic": CLINIC_NAME, "specialty": SPECIALTY,
            "ml": ml, "llm": llm,
            "combined_score": combo,
            "risk_level":  llm.get("risk_level", "MEDIUM"),
            "reasoning":   llm.get("reasoning", ""),
            "qsofa_score": llm.get("qsofa_score", self._qsofa(patient)),
            "actions":     llm.get("actions", []),
            "confidence":  llm.get("confidence", 0.5),
        }