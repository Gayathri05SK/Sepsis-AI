"""
backend/rl/triage_agent.py
Reinforcement Learning Triage Agent — PPO-style tabular Q-learning.
"""

from __future__ import annotations
import os
import pickle
from collections import deque
import numpy as np


# ── Actions ─────────────────────────────────────────────
ACTIONS = {0: "Monitor Patient", 1: "Alert Nurse", 2: "Escalate to ICU"}

ESCALATION_PATHS = {
    0: "Monitor → Vitals q2h → Re-assess",
    1: "Alert Nurse → Review → Repeat tests",
    2: "ICU → Sepsis bundle → Antibiotics STAT",
}

REWARDS = {
    "correct_escalate": +6.0,
    "correct_alert": +3.0,
    "correct_monitor": +2.0,
    "under_triage_severe": -18.0,
    "under_triage_mild": -6.0,
    "over_triage_severe": -2.5,
    "over_triage_mild": -1.0,
}


# ── Policy Network ─────────────────────────────────────
class PolicyNetwork:
    def __init__(self, n_bins=10, lr=0.06, gamma=0.95, epsilon=0.2):
        self.n_bins = n_bins
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.steps = 0

        self.Q = np.zeros((n_bins, 3, 2, 3))

        # Clinical priors
        for b in range(n_bins):
            f = b / n_bins
            self.Q[b, :, :, 0] = (1 - f) * 1.2
            self.Q[b, :, :, 1] = f * 1.0
            self.Q[b, :, :, 2] = (f ** 0.5) * 0.8

        self.buffer = deque(maxlen=8000)
        self.rewards = []

    def _state(self, risk, agree, override):
        b = min(int(risk * self.n_bins), self.n_bins - 1)
        a = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}.get(agree, 1)
        return (b, a, int(override))

    def select(self, risk, agree, override, explore=True):
        if override and risk > 0.82:
            return 2, ACTIONS[2], [0, 0, 1]

        s = self._state(risk, agree, override)

        if explore and np.random.random() < self.epsilon:
            a = int(np.random.choice(3))
        else:
            a = int(np.argmax(self.Q[s]))

        q = self.Q[s]
        probs = np.exp(q - q.max())
        probs = (probs / probs.sum()).tolist()

        return a, ACTIONS[a], probs

    def update(self, sp, action, reward, nsp=None):
        s = self._state(*sp)
        old = self.Q[s][action]

        target = reward
        if nsp:
            ns = self._state(*nsp)
            target += self.gamma * self.Q[ns].max()

        td = target - old
        td = np.clip(td, -2.5, 2.5)

        self.Q[s][action] += self.lr * td
        self.steps += 1
        self.epsilon = max(0.02, self.epsilon * 0.9998)
        self.rewards.append(reward)

        return float(td)

    def batch_update(self, batch=32):
        if len(self.buffer) < batch:
            return 0.0

        idx = np.random.choice(len(self.buffer), batch, replace=False)
        loss = 0.0

        for i in idx:
            e = self.buffer[i]
            loss += abs(self.update(e["sp"], e["a"], e["r"], e.get("nsp")))

        return loss / batch

    def remember(self, sp, a, r, nsp=None):
        self.buffer.append({"sp": sp, "a": a, "r": r, "nsp": nsp})

    @property
    def stats(self):
        return {
            "steps": self.steps,
            "epsilon": round(self.epsilon, 4),
            "buffer": len(self.buffer),
            "avg_reward": round(float(np.mean(self.rewards[-200:])), 3)
            if self.rewards else 0,
        }


# ── RL Agent ───────────────────────────────────────────
class RLTriageAgent:
    def __init__(self, path="models/rl_policy.pkl"):
        self.path = path
        self.policy = PolicyNetwork()
        self.log = []

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "wb") as f:
            pickle.dump(self.policy, f)

    def load(self):
        if os.path.exists(self.path):
            with open(self.path, "rb") as f:
                self.policy = pickle.load(f)

    def decide(self, risk, agree, override, explore=True):
        a, name, probs = self.policy.select(risk, agree, override, explore)

        return {
            "action": name,
            "confidence": max(probs),
            "path": ESCALATION_PATHS[a],
        }

    def feedback(self, sp, action, true_sepsis):
        if true_sepsis:
            reward = REWARDS["correct_escalate"] if action == 2 else REWARDS["under_triage_severe"]
        else:
            reward = REWARDS["correct_monitor"] if action == 0 else REWARDS["over_triage_mild"]

        self.policy.remember(sp, action, reward)
        self.policy.update(sp, action, reward)

        return {"reward": reward}

    # ✅ FIXED FUNCTION
    def pretrain(self, episodes=3000):
        print(f"[RL] Pre-training on {episodes} synthetic episodes …")

        for step in range(episodes):   # ✅ FIXED LOOP
            risk = float(np.random.random())
            agree = np.random.choice(["HIGH", "MEDIUM", "LOW"])
            override = bool(np.random.random() < 0.12)

            sepsis = risk > 0.5

            if override or risk > 0.75:
                expert = 2
            elif risk > 0.45:
                expert = 1
            else:
                expert = 0

            sp = (risk, agree, override)

            action, _, _ = self.policy.select(risk, agree, override)

            if sepsis:
                reward = REWARDS["correct_escalate"] if action == 2 else REWARDS["under_triage_severe"]
            else:
                reward = REWARDS["correct_monitor"] if action == 0 else REWARDS["over_triage_mild"]

            self.policy.remember(sp, action, reward)
            self.policy.update(sp, action, reward)

            if step % 64 == 0:   # ✅ FIXED
                self.policy.batch_update(32)

        self.save()
        print(f"[RL] Pre-training done: {self.policy.stats}")
        return self.policy.stats