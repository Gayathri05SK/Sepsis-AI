"""
backend/main.py
SepsisFed — FastAPI backend
"""

from __future__ import annotations
import os, sys, asyncio, logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

# ── Fix import path ─────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, BASE_DIR)

from backend.agents.clinic_a_agent import ClinicAAgent
from backend.agents.clinic_b_agent import ClinicBAgent
from backend.agents.clinic_c_agent import ClinicCAgent
from backend.federated.aggregator import FederatedAggregator
from backend.rl.triage_agent import RLTriageAgent

# ── Feedback Schema ──────────────────────────────────────
class FeedbackIn(BaseModel):
    state: list  # [risk, agree_idx, override_int]
    action_idx: int
    true_sepsis: bool
    clinic_scores: dict
    final_score: float

# ── Logging ────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("sepsisfed")

# ── App ────────────────────────────────────────────────
app = FastAPI(
    title="SepsisFed API",
    version="1.0.0"
)

# ── CORS ────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files ───────────────────────────────────────
_static = os.path.join(BASE_DIR, "frontend", "static")
if os.path.isdir(_static):
    app.mount("/static", StaticFiles(directory=_static), name="static")

# ── Global objects ─────────────────────────────────────
agent_a = ClinicAAgent()
agent_b = ClinicBAgent()
agent_c = ClinicCAgent()
aggregator = FederatedAggregator()
rl_agent = RLTriageAgent()

executor = ThreadPoolExecutor(max_workers=6)

# ── Startup loader ─────────────────────────────────────
def boot():
    tasks = [
        (agent_a, "data/clinic_a.csv", "models/clinic_a_rf.pkl"),
        (agent_b, "data/clinic_b.csv", "models/clinic_b_xgb.pkl"),
        (agent_c, "data/clinic_c.csv", "models/clinic_c_lr.pkl"),
    ]

    for ag, csv, model in tasks:
        if os.path.exists(model):
            ag.load()
            log.info(f"Loaded {model}")
        elif os.path.exists(csv):
            log.info(f"Training {ag.NAME}...")
            ag.train(csv)
        else:
            log.warning(f"Missing data/model for {ag.NAME}")

    aggregator.load_meta()

    if os.path.exists("models/rl_policy.pkl"):
        rl_agent.load()
        log.info("Loaded RL model")
    else:
        rl_agent.pretrain(2000)

    log.info("Backend ready ✓")

@app.on_event("startup")
async def startup_event():
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(executor, boot)

# ── Schema ─────────────────────────────────────────────
class PatientIn(BaseModel):
    HR_last: Optional[float] = None
    HR_mean: Optional[float] = None
    HR_max: Optional[float] = None

    O2Sat_last: Optional[float] = None
    O2Sat_mean: Optional[float] = None

    Temp_last: Optional[float] = None
    Temp_max: Optional[float] = None

    SBP_last: Optional[float] = None
    MAP_last: Optional[float] = None
    DBP_last: Optional[float] = None

    Resp_last: Optional[float] = None
    Resp_max: Optional[float] = None

    WBC_last: Optional[float] = None
    WBC_mean: Optional[float] = None

    Glucose_last: Optional[float] = None

    Potassium_last: Optional[float] = None
    Hgb_last: Optional[float] = None
    Hct_last: Optional[float] = None

    Creatinine_last: Optional[float] = None
    BUN_last: Optional[float] = None

    Age: float
    Gender: int

    ICULOS: Optional[float] = None
    HospAdmTime: Optional[float] = None

    # Symptoms Text (Paragraph)
    symptoms_text: Optional[str] = ""
    # Checkbox Symptoms
    checkbox_symptoms: Optional[list[str]] = []

    class Config:
        extra = "allow"

# ── Helper ─────────────────────────────────────────────
def fill(p: PatientIn):
    d = p.model_dump()
    # ML features: only keep numeric keys
    numeric_keys = [
        "HR_last", "HR_mean", "HR_max", "O2Sat_last", "O2Sat_mean",
        "Temp_last", "Temp_max", "SBP_last", "MAP_last", "DBP_last",
        "Resp_last", "Resp_max", "WBC_last", "WBC_mean", "Glucose_last",
        "Potassium_last", "Hgb_last", "Hct_last", "Creatinine_last", "BUN_last",
        "Age", "Gender", "ICULOS", "HospAdmTime"
    ]
    return {k: (0.0 if d.get(k) is None else d.get(k)) for k in numeric_keys}

# ── Routes ─────────────────────────────────────────────

# ✅ Serve the HTML frontend at "/"
@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = os.path.join(BASE_DIR, "frontend", "templates", "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>SepsisFed API running 🚀 — frontend not found</h1>")


@app.get("/analytics", response_class=HTMLResponse)
async def analytics():
    html_path = os.path.join(BASE_DIR, "frontend", "templates", "analytics.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Analytics Page not found</h1>")


@app.get("/api/v1/stats")
async def get_stats():
    """Return weights and basic history stats for the analytics page."""
    return {
        "weights": aggregator.aggregate({}, []).get("clinic_weights", {}),
        "history_count": len(aggregator.history),
        "rl_stats": rl_agent.policy.stats
    }


@app.post("/api/v1/feedback")
async def receive_feedback(fb: FeedbackIn):
    """
    Receive clinical feedback to:
    1. Update RL agent policy
    2. Feed aggregator history for meta-model weight adaptation
    3. Generate isolated LLM audit reports for each clinic
    """
    # 1. Update RL
    state_tuple = (fb.state[0], fb.state[1], fb.state[2])
    rl_res = rl_agent.feedback(state_tuple, fb.action_idx, fb.true_sepsis)

    # 2. Update Aggregator History
    aggregator.history.append({
        "score_a": fb.clinic_scores.get("Clinic A"),
        "score_b": fb.clinic_scores.get("Clinic B"),
        "score_c": fb.clinic_scores.get("Clinic C"),
        "final_score": fb.final_score,
        "true_label": int(fb.true_sepsis)
    })
    if len(aggregator.history) % 5 == 0:
        aggregator.update_weights()

    # 3. Generate Isolated Reports (NEW)
    clinic_results = {}
    for name, score in fb.clinic_scores.items():
        clinic_results[name] = {
            "score": score,
            "level": "Unknown", # Can be improved by sending levels from frontend
            "reasoning": "Audit based on provided clinic score.",
            "specialty": "ICU/Emergency"
        }
    
    reports = aggregator.generate_clinic_reports(
        clinic_results, 
        fb.true_sepsis, 
        rl_agent.policy.stats
    )

    return {
        "status": "success",
        "rl_reward": rl_res.get("reward"),
        "clinic_reports": reports,
        "new_weights": aggregator.aggregate({}, []).get("clinic_weights")
    }


@app.get("/api/v1/reports/{clinic_name}")
async def get_clinic_report(clinic_name: str):
    """Fetch the stored analysis.txt for a specific clinic."""
    folder_name = clinic_name.replace(" ", "_").lower()
    file_path = os.path.join(BASE_DIR, "reports", folder_name, "analysis.txt")
    
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        return {"clinic": clinic_name, "content": content}
    return {"error": "Report not found", "clinic": clinic_name}


@app.get("/api/v1/demo")
async def demo():
    return {
        "HR_last": 118,
        "Temp_last": 38.9,
        "SBP_last": 88,
        "Resp_last": 24,
        "O2Sat_last": 92.0,
        "WBC_last": 18.2,
        "Age": 72,
        "Gender": 1,
        "symptoms_text": "I have been feeling very cold and shivering for 2 days, and I feel slightly confused and short of breath today.",
        "checkbox_symptoms": ["Extreme Shivering", "Confusion/Slurred Speech", "Shortness of Breath"]
    }


@app.post("/api/v1/triage")
async def triage(patient: PatientIn):

    data = fill(patient)
    loop = asyncio.get_running_loop()

    # Pass original patient object (for LLM symptoms) and data (for ML)
    results = await asyncio.gather(
        loop.run_in_executor(executor, agent_a.predict, data, patient.symptoms_text, patient.checkbox_symptoms),
        loop.run_in_executor(executor, agent_b.predict, data, patient.symptoms_text, patient.checkbox_symptoms),
        loop.run_in_executor(executor, agent_c.predict, data, patient.symptoms_text, patient.checkbox_symptoms),
    )

    # Federated aggregation
    fed = aggregator.aggregate(data, results, patient.symptoms_text, patient.checkbox_symptoms)

    # RL decision
    rl = rl_agent.decide(
        fed["final_score"],
        fed["agreement"],
        fed["override"]
    )

    meta = fed["meta_analysis"]

    # Build per-clinic scores & levels from real agent results
    per_clinic_scores = {r["clinic"]: round(r["combined_score"], 4) for r in results}
    per_clinic_levels = {r["clinic"]: r["risk_level"] for r in results}

    # Rich key findings — from meta-LLM or rule fallback
    key_findings = meta.get("key_findings", [])
    if not key_findings:
        key_findings = [
            f"Federated risk score: {fed['final_score']:.1%}",
            f"Agent agreement: {fed['agreement']}",
            f"Safety override active: {fed['override']}",
        ]

    # Immediate actions — from meta + per-clinic
    immediate_actions = meta.get("immediate_actions", [])
    if not immediate_actions:
        seen = set()
        for r in results:
            for a in r.get("actions", []):
                if a not in seen:
                    seen.add(a)
                    immediate_actions.append(a)
        immediate_actions = immediate_actions[:5]

    # Cause explanation
    cause_explanation = (
        meta.get("consensus_reason")
        or meta.get("next_steps")
        or "Federated AI decision completed."
    )

    return {
        # ── core ──────────────────────────────────────────────────
        "final_risk_score":  fed["final_score"],
        "final_risk_level":  meta.get("final_risk_level", "MEDIUM"),
        "sepsis_prediction": meta.get("sepsis_prediction", fed["final_score"] > 0.50),

        # ── RL ────────────────────────────────────────────────────
        "rl_action":    rl["action"],
        "rl_path":      rl["path"],
        "confidence":   round(rl["confidence"], 4),

        # ── per-clinic (now populated) ─────────────────────────────
        "per_clinic_scores": per_clinic_scores,
        "per_clinic_levels": per_clinic_levels,
        "per_clinic":        fed["per_clinic"],

        # ── narrative ─────────────────────────────────────────────
        "key_findings":      key_findings,
        "immediate_actions": immediate_actions,
        "cause_explanation": cause_explanation,

        # ── federation meta ───────────────────────────────────────
        "agent_agreement":   fed["agreement"],
        "override":          fed["override"],
        "override_reason":   fed["override_reason"],
        "clinic_weights":    fed["clinic_weights"],
        "weighted_score":    fed["weighted_score"],
    }


@app.get("/api/v1/health")
async def health():
    return {"status": "ok"}


# ── MAIN RUN ───────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )