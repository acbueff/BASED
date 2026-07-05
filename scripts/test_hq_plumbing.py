#!/usr/bin/env python3
"""M0 smoke: verify the h_q query-state plumbing end-to-end.

The M0 gate is "harness emits h_q". This confirms:
  1. pool_query_hidden() returns a (1, 1, D) query state from probe tokens, via the same
     frozen extraction path the chunk hidden states use.
  2. score_and_select() accepts the query_hidden kwarg and runs without error.
  3. With the BASE (query-blind) scorer, passing query_hidden is a NO-OP — selection is
     byte-identical to query_hidden=None — so the ratified F21/O11 panels are unaffected.
     (The A1 head in M3 sets query_mode and makes h_q actually change the selection.)

Run (fenhabbanis, ml env):
    /home/andbu/miniconda3/envs/ml/bin/python scripts/test_hq_plumbing.py
Exit 0 = plumbing verified.
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from transformers import AutoTokenizer

from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION
from scripts.eval_selector_swap import (
    CHUNK_SIZE, load_base_model, build_haste, pool_query_hidden, _scorer_query_mode,
)


def main():
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = load_base_model(device, dtype)
    lora_ckpt = os.path.join(ROOT, "checkpoints", "two_lane_lora_r4.pt")
    model = build_haste(base, device, dtype, tok, ckpt_path=lora_ckpt, lora_rank=4, strategy="learned")

    # 1. h_q pooling shape.
    probe_ids = tok.encode("What is the special magic number?", add_special_tokens=False)
    h_q = pool_query_hidden(model, probe_ids, device)
    D = model._extract_hidden_states(
        torch.tensor(probe_ids, dtype=torch.long, device=device).unsqueeze(0)).shape[-1]
    assert h_q is not None and tuple(h_q.shape) == (1, 1, D), f"h_q shape {None if h_q is None else h_q.shape} != (1,1,{D})"
    print(f"[1/3] pool_query_hidden -> h_q shape {tuple(h_q.shape)}  (D={D})  OK")

    # 2 + 3. score_and_select accepts query_hidden; base (query-blind) scorer => NO-OP.
    torch.manual_seed(0)
    chunk = torch.randint(0, tok.vocab_size, (1, CHUNK_SIZE), device=device)
    ch = model._extract_hidden_states(chunk)
    logits = model.base_model(input_ids=chunk).logits
    loss_mask = torch.ones(1, chunk.shape[1], dtype=torch.bool, device=device)

    def _sel(qh):
        ids, pos, sc = model.token_retainer.score_and_select(
            chunk, chunk_start_pos=0, logits=logits, loss_mask=loss_mask,
            hidden_states=ch, state=None, query_hidden=qh,
        )
        return ids

    print(f"      scorer query_mode = '{_scorer_query_mode(model)}'  (expect 'none' at M0)")
    ids_none = _sel(None)
    ids_hq = _sel(h_q)
    assert torch.equal(ids_none, ids_hq), "base query-blind scorer must ignore h_q (selection changed!)"
    print("[2/3] score_and_select(query_hidden=h_q) ran without error  OK")
    print("[3/3] base query-blind scorer: selection identical with/without h_q (no-op)  OK")
    print("\nM0 h_q plumbing VERIFIED.")


if __name__ == "__main__":
    main()
