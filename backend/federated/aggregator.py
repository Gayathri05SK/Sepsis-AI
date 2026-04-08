"""
backend/federated/aggregator.py
Federated aggregation layer.
"""

from __future__ import annotations
import os, json, pickle
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression

# ── weights (updated by adaptive learning) ─────────────────────────────────
CLINIC_WEIGHTS: dict[str, float] = {
    "Clinic A": 0.33,   # Elderly ICU   — Random Forest / Claude
    "Clinic B": 0.38,   # Adult ICU     — XGBoost / Groq Llama
    "Clinic C": 0.29,   # General ward  — LR / Gemini
}

RISK_BANDS = {
    "LOW":      (0.00, 0.35),
    "MEDIUM":   (0.35, 0.55),
    "HIGH":     (0.55, 0.75),
    "CRITICAL": (0.75, 1.01),
}

META_SYSTEM = """You are the master federation AI for a federated sepsis
triage system.  You receive risk summaries from three independent clinic agents
and must synthesise one final, authoritative triage recommendation.

Safety rule: if ANY agent reports CRITICAL, the final level must be ≥ HIGH.
If ≥ 2 agents agree on a level, that level carries substantial weight.

Return ONLY valid JSON:
{
  "final_risk_score":  <float 0.0–1.0>,
  "final_risk_level":  "<LOW|MEDIUM|HIGH|CRITICAL>",
  "sepsis_prediction": <true|false>,
  "consensus_reason":  "<2–3 sentences explaining the consolidated decision>",
  "key_findings":      ["<finding1>", "<finding2>"],
  "immediate_actions": ["<action1>", "<action2>", "<action3>"],
  "next_steps":        "<what the clinician should do in the next 30 min>",
  "agent_agreement":   "<HIGH|MEDIUM|LOW>",
  "confidence":        <float 0.0–1.0>
}"""

ANTHR_URL = "https://api.anthropic.com/v1/messages"
LLM_MODEL = "claude-3-haiku-20240307"


def _score_to_level(score: float) -> str:
    for lvl, (lo, hi) in RISK_BANDS.items():
        if lo <= score < hi:
            return lvl
    return "HIGH"


class FederatedAggregator:
    def __init__(self, meta_path: str = "models/meta_model.pkl"):
        self.meta_path    = meta_path
        self.meta_model: LogisticRegression | None = None
        self.history: list[dict] = []

    def _weighted_fusion(self, results: list[dict]) -> float:
        total_w, total_s = 0.0, 0.0
        for r in results:
            w = CLINIC_WEIGHTS.get(r["clinic"], 0.33)
            total_s += r["combined_score"] * w
            total_w += w
        return total_s / total_w if total_w else 0.5

    def _safety_override(self, results: list[dict]):
        crit = [r["clinic"] for r in results if r["risk_level"] == "CRITICAL"]
        high = [r["clinic"] for r in results if r["risk_level"] == "HIGH"]
        if crit:
            return 0.92, True, f"CRITICAL flag from: {', '.join(crit)}"
        if len(high) >= 2:
            return 0.78, True, f"HIGH risk from ≥2 clinics: {', '.join(high)}"
        return None, False, ""

    def _agreement(self, results: list[dict]) -> str:
        scores  = [r["combined_score"] for r in results]
        levels  = [r["risk_level"]     for r in results]
        std_s   = float(np.std(scores))
        n_uniq  = len(set(levels))
        if std_s < 0.10 and n_uniq == 1: return "HIGH"
        if std_s < 0.20 and n_uniq <= 2: return "MEDIUM"
        return "LOW"

    def _llm_meta(self, patient: dict, results: list[dict],
                  fed_score: float, override: bool, override_reason: str,
                  agreement: str, symptoms: str = "", signs: list = []) -> dict:
        summaries = "\n".join(
            f"Clinic: {r['clinic']} (Specialty: {r.get('specialty','Sepsis Triage')})\n"
            f"Assessment: Score {r['combined_score']:.3f}, Level {r['risk_level']}\n"
            f"Logic: {str(r.get('reasoning',''))[:300]}"
            for r in results
        )
        
        prompt = f"""
Patient Vitals:
  Age: {patient.get('Age','?')}
  Heart Rate: {patient.get('HR_last','?')}
  Temperature: {patient.get('Temp_last','?')}
  Systolic BP: {patient.get('SBP_last','?')}
  O2 Saturation: {patient.get('O2Sat_last','?')}

Clinician Obs:
  Symptoms: {symptoms if symptoms else 'N/A'}
  Signs: {', '.join(signs) if signs else 'N/A'}

Clinic AI Findings:
{summaries}

Federation Decision:
  Federated Score: {fed_score:.4f}
  Safety Override: {override} ({override_reason})
  Inter-Agent Agreement: {agreement}

Task: Synthesise the final triage recommendation into JSON.
Include: Consensus reason, key findings from vitals/clinics, and immediate actions.
"""

        claude_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        final_json = None

        # ── LLM Layer 1: Claude ──────────────────────────────────
        if claude_key:
            try:
                r = requests.post(
                    ANTHR_URL,
                    headers={"x-api-key": claude_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"},
                    json={"model": LLM_MODEL, "max_tokens": 1000, "system": META_SYSTEM, "messages": [{"role": "user", "content": prompt}]},
                    timeout=25
                )
                if r.status_code == 200:
                    raw = r.json()["content"][0]["text"].strip()
                    raw = raw.split("```")[1].lstrip("json").strip() if "```" in raw else raw
                    final_json = json.loads(raw)
            except: pass

        # ── LLM Layer 2: Groq ────────────────────────────────────
        if not final_json and groq_key:
            try:
                gr = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    json={"model": "llama-3.3-70b-versatile", "messages": [{"role": "system", "content": META_SYSTEM}, {"role": "user", "content": prompt}]}, 
                    timeout=20
                )
                if gr.status_code == 200:
                    raw = gr.json()["choices"][0]["message"]["content"].strip()
                    raw = raw.split("```")[1].lstrip("json").strip() if "```" in raw else raw
                    final_json = json.loads(raw)
            except: pass

        # ── Final Rule-Based Fallback ────────────────────────────
        if final_json:
            return final_json
            
        lvl = _score_to_level(fed_score)
        findings = [f"Vital Signs: Temp {patient.get('Temp_last','?')}°C, BP {patient.get('SBP_last','?')}",
                    f"Federated consensus reached at {fed_score*100:.1f}% confidence."]
        if symptoms: findings.append(f"Clinical notes: {symptoms[:100]}...")

        return {
            "final_risk_score":  round(fed_score, 3),
            "final_risk_level":  lvl,
            "sepsis_prediction": fed_score > 0.50,
            "consensus_reason":  "Clinical meta-consensus based on weighted ensemble distribution.",
            "key_findings":      findings,
            "immediate_actions": ["Continuous hemodynamic monitoring", "Sepsis bundle initiation"],
            "next_steps":        "Bedside review by senior clinician.",
            "agent_agreement":   agreement,
            "confidence":        0.65
        }

    def update_weights(self):
        if len(self.history) < 30: return
        df = pd.DataFrame(self.history).dropna()
        feats = ["score_a", "score_b", "score_c"]
        if not all(f in df.columns for f in feats): return
        X = df[feats].values
        y = (df["true_label"] if "true_label" in df.columns else (df["final_score"] > 0.50)).astype(int).values
        if len(np.unique(y)) < 2: return
        lr = LogisticRegression(C=1.0, max_iter=500)
        lr.fit(X, y)
        coefs = np.abs(lr.coef_[0])
        total = coefs.sum()
        if total > 0:
            CLINIC_WEIGHTS["Clinic A"] = round(float(coefs[0] / total), 3)
            CLINIC_WEIGHTS["Clinic B"] = round(float(coefs[1] / total), 3)
            CLINIC_WEIGHTS["Clinic C"] = round(float(coefs[2] / total), 3)
        self.meta_model = lr
        with open(self.meta_path, "wb") as f:
            pickle.dump({"meta": lr, "weights": dict(CLINIC_WEIGHTS)}, f)

    def load_meta(self):
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "rb") as f:
                d = pickle.load(f)
            self.meta_model = d.get("meta")
            CLINIC_WEIGHTS.update(d.get("weights", {}))

    def aggregate(self, patient: dict, results: list[dict],
                  symptoms: str = "", signs: list = []) -> dict:
        # Defensive programming for empty/null calls
        if not isinstance(patient, dict): patient = {}
        if not isinstance(results, list): results = []

        wt_score   = self._weighted_fusion(results)
        ov_score, ov, or_ = self._safety_override(results)
        final_score = ov_score if ov else wt_score
        agreement   = self._agreement(results)
        meta = self._llm_meta(patient, results, final_score, ov, or_, agreement, symptoms, signs)

        rec = {
            "score_a": next((r["combined_score"] for r in results if r["clinic"] == "Clinic A"), 0.5),
            "score_b": next((r["combined_score"] for r in results if r["clinic"] == "Clinic B"), 0.5),
            "score_c": next((r["combined_score"] for r in results if r["clinic"] == "Clinic C"), 0.5),
            "final_score": final_score,
            "override": ov,
        }
        self.history.append(rec)
        if len(self.history) % 10 == 0: self.update_weights()

        return {
            "weighted_score":  round(wt_score, 4),
            "final_score":     round(final_score, 4),
            "override":        ov,
            "override_reason": or_,
            "agreement":       agreement,
            "meta_analysis":   meta,
            "per_clinic": {
                r["clinic"]: {
                    "score":     r["combined_score"],
                    "level":     r["risk_level"],
                    "reasoning": str(r.get("reasoning",""))[:300],
                    "specialty": r.get("specialty", "")
                }
                for r in results
            },
            "clinic_weights": dict(CLINIC_WEIGHTS),
        }

    def generate_clinic_reports(self, clinic_results: dict, true_outcome: bool, rl_stats: dict) -> dict:
        reports = {}
        outcome_str = "SEPSIS POSITIVE (+)" if true_outcome else "SEPSIS NEGATIVE (-)"
        
        # API Keys for fallback
        claude_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()

        for name, data in clinic_results.items():
            was_correct = (data["score"] > 0.50) == true_outcome
            prompt = f"Clinic: {name}\nSpecialty: {data.get('specialty','Unknown')}\n" \
                     f"Outcome: {outcome_str}\n" \
                     f"Prediction: Score {data['score']:.3f}, Level {data['level']}\n" \
                     f"RL Steps: {rl_stats.get('steps', 0)}\n\n" \
                     f"Task: Write a 100-word clinical assessment report. Suggest 2 tuning improvements."

            txt = "Clinical audit report generation pending."

            # ── Try Claude ─────────────────────────────────────────────
            if claude_key:
                try:
                    r = requests.post(
                        "https://api.anthropic.com/v1/messages",
                        headers={"x-api-key": claude_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"},
                        json={"model": "claude-3-haiku-20240307", "max_tokens": 400, "messages": [{"role": "user", "content": prompt}]},
                        timeout=15
                    )
                    if r.status_code == 200:
                        txt = r.json()["content"][0]["text"].strip()
                    else:
                        print(f"Claude Error: {r.status_code} - {r.text[:200]}")
                except Exception as e:
                    print(f"Claude Exception: {e}")

            # ── Try Groq Fallback ───────────────────────────────────────
            if txt == "Clinical audit report generation pending." and groq_key:
                try:
                    gr = requests.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                        json={"model": "llama-3.3-70b-versatile", "messages": [{"role": "user", "content": prompt}]}, 
                        timeout=15
                    )
                    if gr.status_code == 200:
                        txt = gr.json()["choices"][0]["message"]["content"].strip()
                    else:
                        print(f"Groq Error: {gr.status_code}")
                except:
                    pass

            # ── Final Fallback ──────────────────────────────────────────
            if txt == "Clinical audit report generation pending.":
                accuracy_note = "Model predicted correctly." if was_correct else "Model missed critical sepsis indicators."
                txt = f"Automated Audit: {accuracy_note} Calibration required for {data.get('specialty')} weighting factors."

            # ── Store Report to Text File (NEW) ─────────────────────────
            try:
                folder_name = name.replace(" ", "_").lower()
                folder_path = os.path.join(os.getcwd(), "reports", folder_name)
                os.makedirs(folder_path, exist_ok=True)
                
                file_path = os.path.join(folder_path, "analysis.txt")
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(f"--- CLINICAL AUDIT ANALYSIS: {name} ---\n")
                    f.write(f"Verification: {'CORRECT' if was_correct else 'INCORRECT'}\n")
                    f.write(f"Sepsis Outcome: {outcome_str}\n")
                    f.write("-" * 40 + "\n\n")
                    f.write(txt)
            except Exception as e:
                print(f"Error saving report for {name}: {e}")

            reports[name] = {
                "status": "CORRECT" if was_correct else "INCORRECT",
                "report": txt,
                "improvement_needed": "Low" if was_correct else "CRITICAL"
            }
        return reports