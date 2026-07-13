#!/usr/bin/env python3
"""Human vs. best-model per-task scores on AudioMarathon (numbers from He et al. 2025, Table 3).
Shows where the human-model gap is largest (SER/SAR/ER/ASC/SD) vs. saturated (MC/SGR)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

tasks = ["SER", "SCR", "SED", "MC", "ASC", "SD", "ER", "SAR", "SGR"]
human = [45.1, 88.1, 96.2, 100.0, 100.0, 100.0, 90.8, 71.4, 97.0]
best_model = [26.3, 85.1, 78.4, 100.0, 72.2, 72.3, 54.3, 40.7, 98.0]  # best open/closed per task

x = np.arange(len(tasks)); w = 0.38
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.bar(x - w/2, human, w, label="Human", color="#2b8cbe")
ax.bar(x + w/2, best_model, w, label="Best model", color="#e34a33")
for i, (h, m) in enumerate(zip(human, best_model)):
    ax.annotate(f"{h-m:+.0f}", (i, max(h, m) + 1.5), ha="center", fontsize=8, color="#444")
ax.set_xticks(x); ax.set_xticklabels(tasks)
ax.set_ylabel("Score (F1 / WAR)"); ax.set_ylim(0, 112)
ax.set_title("AudioMarathon: human vs. best model per task (gap labelled)\nSER/ASC/SD/ER/SAR = the openings; MC/SGR = the WALL")
ax.legend(loc="lower right"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "images" / "audiomarathon_tasks.png"
fig.savefig(out, dpi=130); print("wrote", out)
