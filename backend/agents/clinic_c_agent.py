"""
backend/agents/clinic_c_agent.py
Clinic C — General Ward / Younger Adults (Age < 40)
ML backbone : Logistic Regression with polynomial features (scikit-learn)
LLM         : Google Gemini 1.5 Flash
"""

from __future__ import annotations
import os, json, pickle, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import requests

# ── constants ────────────────────────────────────────────────────────────────
CLINIC_NAME  = "Clinic C"
SPECIALTY    = "General Ward / Younger Adults (Age < 40)"
GEMINI_MODEL = "gemini-1.5-flash"
GEMINI_URL   = (f"https://generativelanguage.googleapis.com/v1"
                f"/models/{GEMINI_MODEL}:generateContent")

SYSTEM_PROMPT = """You are an AI sepsis triage agent for a general medical ward
treating predominantly YOUNGER adults (age < 40).

Key considerations for this demographic:
• Young patients can compensate well and present late — DO NOT under-triage
• Normal HR/BP does not exclude early sepsis in fit young adults
• Focus on trend: rising lactate, rising WBC, tachycardia worsening
• Immunocompromise (HIV, chemotherapy, steroids) dramatically elevates risk
• Post-partum and surgical patients are at elevated risk
• NEWS-2 score is helpful: HR, RR, SpO2, SBP, Temp, consciousness

Return ONLY a valid JSON object:
{
  "risk_score": <float 0.0–1.0>,
  "risk_level": "<LOW|MEDIUM|HIGH|CRITICAL>",
  "reasoning": "<2–3 sentence rationale for young-adult context>",
  "news2_estimate": "<brief NEWS-2 interpretation>",
  "actions": ["<action1>", "<action2>", "<action3>"],
  "confidence": <float 0.0–1.0>
}"""


# ── agent class ──────────────────────────────────────────────────────────────
class ClinicCAgent:
    NAME      = CLINIC_NAME
    SPECIALTY = SPECIALTY

    def __init__(self, model_path: str = "models/clinic_c_lr.pkl"):
        self.model_path   = model_path
        self.pipeline     = None
        self.feature_cols: list[str] = []

    # ── training ─────────────────────────────────────────────────────────────
    def train(self, csv_path: str = "data/clinic_c.csv") -> float:
        df = pd.read_csv(csv_path)
        self.feature_cols = [c for c in df.columns
                             if c not in ("Patient_ID", "SepsisLabel")]
        X = df[self.feature_cols].values
        y = df["SepsisLabel"].values

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=42)

        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("poly",   PolynomialFeatures(degree=2, interaction_only=True,
                                          include_bias=False)),
            ("lr",     LogisticRegression(
                           C=0.5, max_iter=2000,
                           class_weight="balanced",
                           solver="saga", random_state=42)),
        ])
        self.pipeline.fit(X_tr, y_tr)

        y_pred = self.pipeline.predict(X_te)
        y_prob = self.pipeline.predict_proba(X_te)[:, 1]
        acc    = accuracy_score(y_te, y_pred)
        auc    = roc_auc_score(y_te, y_prob)

        print(f"\n[{CLINIC_NAME}] Logistic Regression (poly-2) trained")
        print(f"  Accuracy: {acc:.4f}  |  AUC-ROC: {auc:.4f}")
        print(classification_report(y_te, y_pred,
              target_names=["No Sepsis", "Sepsis"], digits=3))
        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump({"pipeline": self.pipeline,
                         "features": self.feature_cols}, f)
        print(f"  Saved → {self.model_path}")
        return acc

    def load(self):
        with open(self.model_path, "rb") as f:
            d = pickle.load(f)
        self.pipeline, self.feature_cols = d["pipeline"], d["features"]

    # ── ML inference ─────────────────────────────────────────────────────────
    def _ml_predict(self, patient: dict) -> dict:
        X    = np.array([[float(patient.get(c, 0) or 0) for c in self.feature_cols]])
        prob = float(self.pipeline.predict_proba(X)[0, 1])
        conf = float(max(self.pipeline.predict_proba(X)[0]))
        return {"ml_prob": round(prob, 4), "ml_pred": int(prob > 0.50),
                "ml_conf": round(conf, 4)}

    # ── NEWS-2 estimate ───────────────────────────────────────────────────────
    @staticmethod
    def _news2(patient: dict) -> str:
        rr  = float(patient.get("Resp_last",  16) or 16)
        spo = float(patient.get("O2Sat_last", 98) or 98)
        sbp = float(patient.get("SBP_last",  120) or 120)
        hr  = float(patient.get("HR_last",    80) or 80)
        tmp = float(patient.get("Temp_last",37.0) or 37.0)
        score = 0
        if rr < 12 or rr > 24: score += 2
        if spo < 92:            score += 3
        elif spo < 94:          score += 1
        if sbp < 90:            score += 3
        elif sbp < 100:         score += 2
        if hr > 130:            score += 3
        elif hr > 110:          score += 2
        if tmp < 35:            score += 3
        elif tmp > 39:          score += 2
        cat = ("HIGH" if score >= 7 else
               "MEDIUM-HIGH" if score >= 5 else
               "MEDIUM" if score >= 3 else "LOW")
        return f"NEWS-2 ≈ {score} ({cat} risk)"

    # ── LLM inference ────────────────────────────────────────────────────────
    def _llm_predict(self, patient: dict, ml: dict, symptoms_text: str = "", checkbox_symptoms: list = []) -> dict:
        news2 = self._news2(patient)
        prompt = f"""
Clinic C — General Ward patient (Age < 40) assessment:
  Age            : {patient.get('Age','?')}
  Heart Rate     : {patient.get('HR_last','?')} bpm
  Temperature    : {patient.get('Temp_last','?')} °C
  Systolic BP    : {patient.get('SBP_last','?')} mmHg
  SpO2           : {patient.get('O2Sat_last','?')} %
  Resp Rate      : {patient.get('Resp_last','?')} /min
  WBC            : {patient.get('WBC_last','?')} ×10³/µL
  {news2}

Patient Symptoms (Reported):
  "{symptoms_text if symptoms_text else 'None provided'}"

Other Clinical Signs Observed:
  {', '.join(checkbox_symptoms) if checkbox_symptoms else 'None'}

ML pre-assessment (Logistic Regression):
  Sepsis probability : {ml['ml_prob']}
  Prediction         : {"Sepsis" if ml['ml_pred'] else "No Sepsis"}

Assess this young adult and return JSON only.
"""
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        # Use v1beta-fixed URL with fallback to gemini-pro if flash 404s
        model   = "gemini-pro"
        url     = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"
        body = {
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": {"maxOutputTokens": 512, "temperature": 0.1},
        }
        try:
            r = requests.post(url, json=body, timeout=30)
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
                return self._rule_fallback(patient, ml, news2, f"API {r.status_code}: {r.text[:500]}")
            raw = (r.json()["candidates"][0]["content"]["parts"][0]["text"].strip())
            raw = raw.split("```")[1].lstrip("json").strip() if "```" in raw else raw
            return json.loads(raw)
        except Exception as exc:
            return self._rule_fallback(patient, ml, news2, str(exc))

    # ── fallback ─────────────────────────────────────────────────────────────
    @staticmethod
    def _rule_fallback(patient: dict, ml: dict, news2: str, reason: str) -> dict:
        score = ml["ml_prob"]
        hr    = float(patient.get("HR_last",  80) or 80)
        rr    = float(patient.get("Resp_last", 16) or 16)
        sbp   = float(patient.get("SBP_last", 120) or 120)
        if hr > 110:  score = min(1.0, score + 0.10)
        if rr >= 22:  score = min(1.0, score + 0.10)
        if sbp < 100: score = min(1.0, score + 0.12)
        lvl = ("CRITICAL" if score > 0.75 else
               "HIGH"     if score > 0.50 else
               "MEDIUM"   if score > 0.30 else "LOW")
        return {
            "risk_score": round(score, 3), "risk_level": lvl,
            "reasoning": f"[Rule-based — LLM unavailable: {reason[:80]}]",
            "news2_estimate": news2,
            "actions": ["Review full obs chart", "Repeat bloods in 4h",
                        "Low threshold for senior review"],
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
            "ml": ml, "llm": llm,
            "combined_score": combo,
            "risk_level":     llm.get("risk_level", "MEDIUM"),
            "reasoning":      llm.get("reasoning", ""),
            "news2_estimate": llm.get("news2_estimate", ""),
            "actions":        llm.get("actions", []),
            "confidence":     llm.get("confidence", 0.5),
        }