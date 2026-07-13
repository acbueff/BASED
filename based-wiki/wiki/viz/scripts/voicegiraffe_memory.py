#!/usr/bin/env python3
"""VoiceGiraffe: Causal Alignment vs. Event Tracking (numbers from Ye et al. 2026, Table 2).
Models sit below the diagonal (Causal > Event = memory bottleneck); humans sit above it."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# (label, causal, event_tracking)
pts = [
    ("Human", 52.24, 61.11),
    ("Gemini-2.5-Pro (E2E)", 74.40, 72.20),
    ("Audio-Flamingo-3", 64.40, 40.40),
    ("Qwen2.5-Omni", 43.20, 30.80),
    ("MiMo-Audio", 40.40, 23.60),
    ("MOSS-Audio", 35.20, 26.00),
]
fig, ax = plt.subplots(figsize=(6.6, 6.2))
ax.plot([0, 100], [0, 100], "--", color="#888", lw=1, label="Y = X (balanced)")
for label, ca, et in pts:
    is_human = label == "Human"
    ax.scatter(ca, et, s=90, color="#2b8cbe" if is_human else "#e34a33",
               edgecolor="k", zorder=3, marker="*" if is_human else "o")
    ax.annotate(label, (ca, et), textcoords="offset points", xytext=(6, 5), fontsize=8)
ax.fill_between([0, 100], [0, 100], 0, color="#e34a33", alpha=0.06)
ax.text(70, 12, "Memory bottleneck\n(Causal > Event)", color="#e34a33", fontsize=9, ha="center")
ax.set_xlabel("Causal Alignment (%)"); ax.set_ylabel("Event Tracking (%)")
ax.set_xlim(0, 100); ax.set_ylim(0, 100)
ax.set_title("VoiceGiraffe: models fail Event Tracking (below diagonal);\nhumans do the opposite (above) — the A5 opening")
ax.legend(loc="upper left"); ax.grid(alpha=0.3)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "images" / "voicegiraffe_memory.png"
fig.savefig(out, dpi=130); print("wrote", out)
