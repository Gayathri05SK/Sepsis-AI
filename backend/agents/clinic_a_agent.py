"""
backend/agents/clinic_a_agent.py
Clinic A — Elderly ICU (Age ≥ 65)
ML backbone : Random Forest  (scikit-learn)
LLM         : Claude claude-sonnet-4-20250514 via Anthropic API
"""

from __future__ import annotations
import os, json, pickle, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, roc_auc_score,
                              classification_report)
from sklearn.preprocessing import StandardScaler
import requests

# ── constants ────────────────────────────────────────────────────────────────
CLINIC_NAME  = "Clinic A"
SPECIALTY    = "Elderly ICU (Age ≥ 65)"
LLM_MODEL    = "claude-3-haiku-20240307"
ANTHR_URL    = "https://api.anthropic.com/v1/messages"

SYSTEM_PROMPT = """You are a critical-care AI triage agent specialising in
ELDERLY ICU patients (age ≥ 65). Your job is to assess sepsis risk using
SIRS/SEPSIS-3 criteria, adjusted for elderly physiology:

Key elderly-specific rules
- Fever threshold is lower: Temp > 37.8 °C is significant (not 38.3 °C)
- Confusion / delirium is a red-flag even without fever
- Hypothermia (< 36 °C) is an equally serious sign
- Low WBC (< 4) is as dangerous as high WBC (> 12)
- Heart rate may be blunted by beta-blockers despite severe sepsis

Return ONLY a valid JSON object — no preamble, no markdown:
{
  "risk_score": <float 0.0–1.0>,
  "risk_level": "<LOW|MEDIUM|HIGH|CRITICAL>",
  "reasoning": "<2–3 sentence clinical rationale>",
  "actions": ["<action1>", "<action2>", "<action3>"],
  "confidence": <float 0.0–1.0>
}"""


# ── agent class ──────────────────────────────────────────────────────────────
class ClinicAAgent:
    NAME       = CLINIC_NAME
    SPECIALTY  = SPECIALTY

    def __init__(self, model_path: str = "models/clinic_a_rf.pkl"):
        self.model_path = model_path
        self.rf: RandomForestClassifier | None = None
        self.scaler: StandardScaler | None = None
        self.feature_cols: list[str] = []

    # ── training ─────────────────────────────────────────────────────────────
    def train(self, csv_path: str = "data/clinic_a.csv") -> float:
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

        self.rf = RandomForestClassifier(
            n_estimators=300, max_depth=12,
            min_samples_split=4, class_weight="balanced",
            n_jobs=-1, random_state=42)
        self.rf.fit(X_tr, y_tr)

        y_pred = self.rf.predict(X_te)
        y_prob = self.rf.predict_proba(X_te)[:, 1]
        acc    = accuracy_score(y_te, y_pred)
        auc    = roc_auc_score(y_te, y_prob)

        print(f"\n[{CLINIC_NAME}] Random Forest trained")
        print(f"  Accuracy: {acc:.4f}  |  AUC-ROC: {auc:.4f}")
        print(classification_report(y_te, y_pred,
                                     target_names=["No Sepsis", "Sepsis"],
                                     digits=3))
        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump({"rf": self.rf, "scaler": self.scaler,
                         "features": self.feature_cols}, f)
        print(f"  Saved → {self.model_path}")
        return acc

    def load(self):
        with open(self.model_path, "rb") as f:
            d = pickle.load(f)
        self.rf, self.scaler, self.feature_cols = d["rf"], d["scaler"], d["features"]

    # ── ML inference ─────────────────────────────────────────────────────────
    def _ml_predict(self, patient: dict) -> dict:
        row = pd.DataFrame([patient])
        X   = np.zeros((1, len(self.feature_cols)))
        for i, col in enumerate(self.feature_cols):
            X[0, i] = float(patient.get(col, 0) or 0)
        X_sc  = self.scaler.transform(X)
        prob  = float(self.rf.predict_proba(X_sc)[0, 1])
        pred  = int(prob > 0.50)
        conf  = float(max(self.rf.predict_proba(X_sc)[0]))
        return {"ml_prob": round(prob, 4), "ml_pred": pred, "ml_conf": round(conf, 4)}

    # ── LLM inference ────────────────────────────────────────────────────────
    def _llm_predict(self, patient: dict, ml: dict, symptoms_text: str = "", checkbox_symptoms: list = []) -> dict:
        prompt = f"""
Clinic A — ELDERLY ICU patient assessment:
  Age            : {patient.get('Age','?')}
  Heart Rate     : {patient.get('HR_last','?')} bpm
  Temperature    : {patient.get('Temp_last','?')} °C
  Systolic BP    : {patient.get('SBP_last','?')} mmHg
  SpO2           : {patient.get('O2Sat_last','?')} %
  Resp Rate      : {patient.get('Resp_last','?')} /min
  WBC            : {patient.get('WBC_last','?')} ×10³/µL

Patient Symptoms (Reported):
  "{symptoms_text if symptoms_text else 'None provided'}"

Other Clinical Signs Observed:
  {', '.join(checkbox_symptoms) if checkbox_symptoms else 'None'}

ML pre-assessment (Random Forest):
  Sepsis probability : {ml['ml_prob']}
  Prediction         : {"Sepsis" if ml['ml_pred'] else "No Sepsis"}
  Model confidence   : {ml['ml_conf']}

Assess this elderly patient for sepsis and return JSON only.
"""
        headers = {
            "Content-Type": "application/json",
            "x-api-key": os.environ.get("ANTHROPIC_API_KEY", "").strip(),
            "anthropic-version": "2023-06-01",
        }
        body = {
            "model": LLM_MODEL, "max_tokens": 512,
            "messages": [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{prompt}"}],
        }
        try:
            r = requests.post(ANTHR_URL, headers=headers, json=body, timeout=30)
            if r.status_code != 200:
                # ── FALLBACK TO GROQ ────────────────────────────────────
                log = os.environ.get("GROQ_API_KEY", "").strip()
                if log:
                    g_url = "https://api.groq.com/openai/v1/chat/completions"
                    g_headers = {"Authorization": f"Bearer {log}", "Content-Type": "application/json"}
                    g_body = {
                        "model": "llama-3.3-70b-versatile",
                        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, 
                                     {"role": "user", "content": prompt}],
                    }
                    gr = requests.post(g_url, headers=g_headers, json=g_body, timeout=20)
                    if gr.status_code == 200:
                        raw = gr.json()["choices"][0]["message"]["content"].strip()
                        raw = raw.split("```")[1].lstrip("json").strip() if "```" in raw else raw
                        return json.loads(raw)
                return self._rule_fallback(patient, ml, f"API {r.status_code}: {r.text[:500]}")
            raw = r.json()["content"][0]["text"].strip()
            raw = raw.split("```")[1].lstrip("json").strip() if "```" in raw else raw
            return json.loads(raw)
        except Exception as exc:
            return self._rule_fallback(patient, ml, str(exc))

    # ── rule-based fallback ───────────────────────────────────────────────────
    @staticmethod
    def _rule_fallback(patient: dict, ml: dict, reason: str) -> dict:
        score = ml["ml_prob"]
        hr    = patient.get("HR_last", 80) or 80
        temp  = patient.get("Temp_last", 37) or 37
        sbp   = patient.get("SBP_last", 120) or 120
        wbc   = patient.get("WBC_last", 8) or 8
        if temp > 38.5 or temp < 36:  score = min(1.0, score + 0.12)
        if hr > 100:                  score = min(1.0, score + 0.10)
        if sbp < 100:                 score = min(1.0, score + 0.15)
        if wbc > 12 or wbc < 4:       score = min(1.0, score + 0.10)
        lvl = ("CRITICAL" if score > 0.75 else
               "HIGH"     if score > 0.50 else
               "MEDIUM"   if score > 0.30 else "LOW")
        return {
            "risk_score": round(score, 3), "risk_level": lvl,
            "reasoning": f"[Rule-based fallback — LLM unavailable: {reason[:80]}]",
            "actions": ["Blood cultures ×2", "IV access + fluid challenge",
                        "Vitals q1h, call MD if deterioration"],
            "confidence": 0.55,
        }

    # ── full predict ─────────────────────────────────────────────────────────
    def predict(self, patient: dict, symptoms_text: str = "", checkbox_symptoms: list = []) -> dict:
        ml  = self._ml_predict(patient)
        llm = self._llm_predict(patient, ml, symptoms_text, checkbox_symptoms)
        combo = round(0.40 * ml["ml_prob"]
                      + 0.60 * float(llm.get("risk_score", ml["ml_prob"])), 4)
        return {
            "clinic": CLINIC_NAME, "specialty": SPECIALTY,
            "ml":  ml, "llm": llm,
            "combined_score": combo,
            "risk_level":     llm.get("risk_level", "MEDIUM"),
            "reasoning":      llm.get("reasoning", ""),
            "actions":        llm.get("actions", []),
            "confidence":     llm.get("confidence", 0.5),
        }