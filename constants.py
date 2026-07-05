"""
HASTE — Hierarchical Accumulated State Token Encoding
IMMUTABLE constants for the autoresearch experiment loop.
Do NOT modify during experiments.
"""

import os

# ── Hardware ──────────────────────────────────────────────────────────────────
DEVICE = "cuda"
GPU_MEMORY_GB = 95
PYTHON_BIN = "/home/andbu/miniconda3/envs/ml/bin/python"
NUM_WORKERS = 4

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
CHECKPOINTS_DIR = os.path.join(PROJECT_DIR, "checkpoints")
RESULTS_TSV = os.path.join(PROJECT_DIR, "results.tsv")
MODELS_CACHE = os.environ.get(
    "HF_HOME", os.path.expanduser("~/.cache/huggingface")
)

# ── Base Model ────────────────────────────────────────────────────────────────
# HASTE_BASE_MODEL env override (3B de-confound probe / scale work): unset -> the canonical 1.5B
# (byte-identical default; the whole 1.5B program is unaffected). Set e.g. HASTE_BASE_MODEL=Qwen/Qwen2.5-3B
# to swap the frozen decoder. hidden_dim is derived from the model config downstream (models/haste_model.py),
# so the selector/gist/LoRA auto-dimension; BASE_MODEL_HIDDEN below is the 1.5B constant, used ONLY by the
# ICAE-baseline scripts (irrelevant to the HASTE pipeline).
BASE_MODEL_ID = os.environ.get("HASTE_BASE_MODEL", "Qwen/Qwen2.5-1.5B")
BASE_MODEL_HIDDEN = 1536
BASE_MODEL_LAYERS = 28
BASE_MODEL_HEADS = 12
BASE_MODEL_KV_HEADS = 2

SCALE_MODEL_ID = "Qwen/Qwen2.5-7B"

# ── Dataset ──────────────────────────────────────────────────────────────────
PG19_DATASET_ID = "emozilla/pg19"  # Parquet mirror of deepmind/pg19

# ── Training Fixed ────────────────────────────────────────────────────────────
PRECISION = "bfloat16"
OPTIMIZER = "AdamW"
LR_SCHEDULER = "cosine"
WARMUP_STEPS = 500
MAX_GRAD_NORM = 1.0
SEED = 42

# ── Metric Weights ────────────────────────────────────────────────────────────
PROXY_WEIGHTS = {
    "synthetic_recall": 0.50,
    "context_recovery": 0.30,
    "throughput": 0.20,
}

FULL_WEIGHTS = {
    "ruler_128k": 0.50,
    "secondary": 0.20,
    "icelandic": 0.15,
    "context_recovery": 0.10,
    "throughput": 0.05,
}

# ── Hard Constraints ──────────────────────────────────────────────────────────
MAX_ENCODER_PARAM_RATIO = 0.10
MIN_THROUGHPUT_RATIO = 0.5

# ── Time Budgets (seconds) ────────────────────────────────────────────────────
MAX_SMOKE_SECONDS = 120
MAX_QUICK_SECONDS = 600
MAX_FULL_SECONDS = 7200

# ── Evaluation ────────────────────────────────────────────────────────────────
EVAL_CONTEXT_LENGTHS = [4096, 8192, 16384, 32768, 65536, 131072]
EVAL_LANGUAGES = ["en", "de", "sv", "is", "fo"]

# ── Smoke Test ────────────────────────────────────────────────────────────────
SMOKE_TRAIN_STEPS = 50
SMOKE_CHUNK_SIZE = 512
SMOKE_NUM_CHUNKS = 2
