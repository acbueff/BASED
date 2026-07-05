#!/usr/bin/env python3
"""RED-TEAM probe (lane: 'needle_supervised_target=0.464 is a WIRING ARTIFACT of the A1 query path').

Decisive test: re-derive the A1 query-conditioned §A.4 gate on the SAME PG19 gate slice, but vary h_q:
  (A) actual  = reconstructed synth_qy h_q per chunk  -> MUST reproduce the published 0.464 needle anchor.
  (Z) zeros   = h_q := 0 (the OOD safety probe).
  (R) random  = h_q from a DERANGED other chunk's reconstructed query (seed 4242 derangement).
  (blind)     = F31-blind (query_mode='none', h_q=None) on the same slice -> the published 0.204 control.

The needle_supervised_target anchor is computed QUERY-BLIND (clean.pt on h_i) and is byte-identical across
ALL arms (same slice, same compute_chunk_anchors). So the ONLY thing that moves the A1<->clean correlation
is the A1 head's per-token SCORES, which change only via h_q.

Interpretation:
  * If rho(A1,clean) ~0.46 PERSISTS under zeros/random h_q  -> the alignment is NOT driven by the query
    content -> it is a property of the h_i path that the query wiring merely passes through -> the
    +0.26 'query effect' is a wiring/architecture artifact, NOT real needle-alignment.  => ATTACK LANDS.
  * If rho(A1,clean) REGRESSES toward the blind 0.204 under zeros/random h_q -> the alignment is genuinely
    driven by the (real) query content -> a real query effect, not a wiring artifact. => ATTACK REFUTED.

Reuses the SHIPPED gate machinery verbatim (no re-implementation)."""
import json, os, sys, random as pyr
os.environ.setdefault("LC_ALL", "C")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train_downstream_selector import (
    BASE_MODEL_ID, MODELS_CACHE, CHUNK_SIZE, PRECISION, CLEAN_CKPT,
    gate_trained_selector_core)
from evaluation.paper_artifact import DISJOINTNESS_ANCHORS
from scripts.mine_downstream_labels import (
    build_gate_slice, synth_qy, _span_bounds, compute_chunk_anchors, GATE_SYNTH_SEED_OFFSET)
from scripts.eval_selector_swap import build_haste, pool_query_hidden, _scorer_query_mode
from models.retention import LearnedTokenScorer

A1_CKPT = "learned_token_scorer_a1_query_s42.pt"
labels = json.load(open("downstream_labels_s42.json")); meta = labels["_meta"]
SEED = meta["miner_seed"]; SPAN = meta["span_len"]; GATE_N = meta["gate_chunks"]
DERANGE = 4242
dev = "cuda"
dt = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16

tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
gate_chunks = build_gate_slice(tok, GATE_N, CHUNK_SIZE, SEED)
print(f"[probe] {len(gate_chunks)} gate chunks, span={SPAN}, seed={SEED}")

# Reconstruct the per-chunk synth_qy query ids (the SAME deterministic RNG the shipped gate uses).
q_ids_by_chunk, recon = [], []
for ch in gate_chunks:
    q_ids, y_ids, plo, phi = synth_qy(tok, ch, SPAN, pyr.Random(SEED + GATE_SYNTH_SEED_OFFSET),
                                      q_ctx=24, y_len=24)
    q_ids_by_chunk.append(q_ids)
    recon.append((y_ids, plo, phi))

# A deranged permutation of the chunk index for the 'random-other' h_q (no fixed point), seed 4242.
N = len(gate_chunks)
perm = list(range(N))
rng = pyr.Random(DERANGE)
while True:
    rng.shuffle(perm)
    if all(perm[i] != i for i in range(N)):
        break

# ── Load the A1 head exactly as eval does; score the slice under each h_q regime in ONE model. ──
base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dt, trust_remote_code=True).to(dev).eval()
model = build_haste(base, dev, dt, tok, ckpt_path=None, lora_rank=0,
                    strategy="learned", scorer_ckpt=A1_CKPT)
assert _scorer_query_mode(model) == "query", "A1 ckpt must load query-aware"

# Pre-pool h_q for each chunk (actual) once.
hq_actual = [pool_query_hidden(model, q_ids_by_chunk[ci], dev) for ci in range(N)]
D = hq_actual[0].shape[-1]

@torch.no_grad()
def score_slice(hq_mode):
    out = []
    for ci, ch in enumerate(gate_chunks):
        chunk = torch.tensor(ch[:CHUNK_SIZE], dtype=torch.long, device=dev).unsqueeze(0)
        h = model._extract_hidden_states(chunk)
        if hq_mode == "actual":
            h_q = hq_actual[ci]
        elif hq_mode == "zeros":
            h_q = torch.zeros(1, 1, D, device=dev, dtype=h.dtype)
        elif hq_mode == "random":
            h_q = hq_actual[perm[ci]]
        else:
            raise ValueError(hq_mode)
        per_tok = model.token_retainer.compute_learned_scores(h, h_q=h_q)
        out.append(per_tok[0].float().cpu().numpy())
    return out

scores = {m: score_slice(m) for m in ("actual", "zeros", "random")}
del model, base
torch.cuda.empty_cache()

# ── Anchors: byte-identical across arms. Compute once with the real backbones + clean.pt scorer. ──
base_sdpa = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dt, trust_remote_code=True).to(dev).eval()
base_eager = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dt, trust_remote_code=True,
    attn_implementation="eager").to(dev).eval()
clean = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
clean.load_state_dict(torch.load(CLEAN_CKPT, map_location="cpu", weights_only=True))
clean = clean.to(dev).eval()

anchor_by_chunk = {a: [] for a in DISJOINTNESS_ANCHORS}
bounds_by_chunk, scores_pooled = [], {m: [] for m in scores}
for ci, ch in enumerate(gate_chunks):
    y_ids, plo, phi = recon[ci]
    bounds = _span_bounds(len(ch), SPAN, plo, phi)
    bounds_by_chunk.append(bounds)
    anchors = compute_chunk_anchors(ch, bounds, y_ids, plo, phi, SPAN,
                                    base_eager, base_sdpa, clean, dev, dt)
    for a in DISJOINTNESS_ANCHORS:
        anchor_by_chunk[a].append(anchors[a])
    for m in scores:
        pt = np.asarray(scores[m][ci], dtype=float)
        scores_pooled[m].append(np.array([float(pt[s:e].mean()) for (s, e) in bounds], dtype=float))
del base_sdpa, base_eager, clean
torch.cuda.empty_cache()

# ── Run the SHIPPED cluster-bootstrap gate core for each h_q regime. ──
res = {}
for m in scores:
    gate = gate_trained_selector_core(scores_pooled[m], anchor_by_chunk, arm_name=f"A1_hq_{m}", seed=SEED)
    res[m] = {a: round(float(gate["spearman_upper_ci"][a]), 4) for a in DISJOINTNESS_ANCHORS}

summary = {
    "_doc": "RED-TEAM h_q ablation of the A1 needle_supervised_target=0.464 anchor. Same slice/anchors; only h_q varies.",
    "published_A1_actual_needle": 0.464,
    "published_F31_blind_needle": 0.204,
    "needle_supervised_target_upper_ci_by_hq": {m: res[m]["needle_supervised_target"] for m in scores},
    "full_per_anchor_by_hq": res,
    "interpretation_rule": "persists under zeros/random => artifact (LANDS); regresses toward 0.204 => real query effect (REFUTED)",
}
print(json.dumps(summary, indent=2))
json.dump(summary, open("scratchpad/a1_hq_ablation_redteam.json", "w"), indent=2)
print("wrote scratchpad/a1_hq_ablation_redteam.json")
