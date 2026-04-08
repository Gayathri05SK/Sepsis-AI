"""
train_all.py

One-shot pipeline:
  1. Preprocess raw dataset → clinic_a/b/c.csv
  2. Train ML models for each clinic
  3. Pre-train RL agent

Run once before starting the server.
"""

import sys
import os
import shutil

# Ensure local imports work
sys.path.insert(0, os.path.dirname(__file__))

# Path to dataset
RAW_FILE = os.path.join("data", "Sepsis.xlsx")


def ensure_dataset():
    """Ensure dataset exists in data/ folder."""
    if os.path.exists(RAW_FILE):
        return

    print("\n⚠️ Dataset not found in data/ folder. Searching...")

    candidates = [
        os.path.join("data", "Sepsis.csv"),
        os.path.join("..", "Sepsis.xlsx"),
        os.path.join("..", "Dataset.csv"),
        os.path.join(os.path.expanduser("~"), "Sepsis.xlsx"),
        os.path.join(os.path.expanduser("~"), "Dataset.csv"),
        os.path.join("/tmp", "Sepsis.xlsx"),
    ]

    found = next((p for p in candidates if os.path.exists(p)), None)

    if found:
        os.makedirs("data", exist_ok=True)
        shutil.copy(found, RAW_FILE)
        print(f"  ✅ Copied dataset from: {found}")
    else:
        print("\n❌ Dataset not found!")
        print(f"   Place your dataset here: {os.path.abspath(RAW_FILE)}")
        sys.exit(1)


def main():
    print("=" * 62)
    print("  SepsisFed — Full Training Pipeline")
    print("=" * 62)

    # ── 0. Ensure dataset ───────────────────────────────────────
    ensure_dataset()

    # ── 1. Preprocess ───────────────────────────────────────────
    print("\n── Preprocessing Data ───────────────────────────────")
    try:
        from data.preprocess import run as preprocess
        stats = preprocess()
    except Exception as e:
        print(f"\n❌ Preprocessing failed: {e}")
        sys.exit(1)

    # ── 2. Train ML Models ──────────────────────────────────────
    print("\n── Training ML Models ──────────────────────────────")

    try:
        from backend.agents.clinic_a_agent import ClinicAAgent
        from backend.agents.clinic_b_agent import ClinicBAgent
        from backend.agents.clinic_c_agent import ClinicCAgent

        os.makedirs("models", exist_ok=True)

        ag_a = ClinicAAgent()
        acc_a = ag_a.train("data/clinic_a.csv")

        ag_b = ClinicBAgent()
        acc_b = ag_b.train("data/clinic_b.csv")

        ag_c = ClinicCAgent()
        acc_c = ag_c.train("data/clinic_c.csv")

    except Exception as e:
        print(f"\n❌ ML Training failed: {e}")
        sys.exit(1)

    # ── 3. Pre-train RL Agent ───────────────────────────────────
    print("\n── Pre-training RL Agent ──────────────────────────")

    try:
        from backend.rl.triage_agent import RLTriageAgent

        rl = RLTriageAgent()

        # FIX: ensure integer loop inside RL agent
        rl_stats = rl.pretrain(3000)

    except Exception as e:
        print(f"\n❌ RL Training failed: {e}")
        print("👉 Fix: Ensure your RL loop uses 'for step in range(episodes)'")
        sys.exit(1)

    # ── Summary ────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  ✅ Training Complete!")
    print("=" * 62)

    print("\n📊 Dataset Stats:")
    for k, v in stats.items():
        print(f"  {k}: {v['rows']:>6,} rows | sepsis={v['sepsis_rate']:.1%}")

    print("\n🤖 Model Performance:")
    print(f"  Clinic A (Random Forest):        Accuracy = {acc_a:.4f}")
    print(f"  Clinic B (XGBoost/GBM):          Accuracy = {acc_b:.4f}")
    print(f"  Clinic C (Logistic Regression):  Accuracy = {acc_c:.4f}")

    print("\n🧠 RL Agent:")
    print(f"  Steps: {rl_stats.get('steps', 'N/A')}")
    print(f"  Epsilon: {rl_stats.get('epsilon', 'N/A')}")

    print("\n💾 Models saved in: models/")
    print("\n🚀 Start server with:")
    print("   uvicorn backend.main:app --host 0.0.0.0 --port 8000")

    print("=" * 62)


if __name__ == "__main__":
    main()