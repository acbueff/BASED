#!/usr/bin/env python3
"""Selector generalization check: test learned scorer with varied needle templates.

Tests whether the learned token scorer (trained on PG19 + "The special code is X."
template) generalizes to:
  1. Different needle sentence templates
  2. Different fact formats (names, dates, numbers)
  3. (Optional) Different haystack source text

This protects against "selector overfits NIAH template" criticism.

Usage:
    python scripts/eval_selector_generalization.py [--n-per 10] [--seed 42]

Outputs:
    paper_results_selector_generalization.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HASTE_ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda"
DTYPE = torch.bfloat16
BASE_MODEL_ID = os.environ.get("HASTE_BASE_MODEL", "Qwen/Qwen2.5-1.5B")  # HASTE_BASE_MODEL override (3B probe); unset -> 1.5B
PG19_DATASET_ID = "emozilla/pg19"
CHUNK_SIZE = 2048
NUM_CHUNKS = 4

CONTEXT_LENGTHS = [4096, 8192, 16384]
DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]

# ── Needle templates ──
# Each template: (name, needle_fn, probe_fn)
# needle_fn(secret) -> needle sentence
# probe_fn(secret) -> (probe_prefix, answer_str)

TEMPLATES = {
    "original": {
        "desc": "The special code is {X}. (training template)",
        "needle": lambda s: f"The special code is {s}.",
        "probe": lambda s: ("The special code is ", s),
    },
    "password": {
        "desc": "The password for the vault is {X}.",
        "needle": lambda s: f"The password for the vault is {s}.",
        "probe": lambda s: ("The password for the vault is ", s),
    },
    "remember": {
        "desc": "Remember this number: {X}.",
        "needle": lambda s: f"Remember this number: {s}.",
        "probe": lambda s: ("Remember this number: ", s),
    },
    "answer_is": {
        "desc": "The answer to the question is {X}.",
        "needle": lambda s: f"The answer to the question is {s}.",
        "probe": lambda s: ("The answer to the question is ", s),
    },
    "name": {
        "desc": "The secret agent's name is {X}. (alphabetic fact)",
        "needle": lambda s: f"The secret agent's name is {s}.",
        "probe": lambda s: ("The secret agent's name is ", s),
    },
}

# Name-style secrets for the "name" template
AGENT_NAMES = [
    "Falcon", "Oracle", "Cipher", "Phoenix", "Whisper",
    "Shadow", "Raven", "Specter", "Viper", "Archer",
    "Sterling", "Monarch", "Horizon", "Tempest", "Zenith",
]


from evaluation.niah_trials import load_pg19_docs


def generate_trials(docs, tokenizer, rng, template_name, n_per=10):
    """Generate NIAH trials for a specific template.

    Uses the same haystack construction and insertion formula as the shared
    niah_trials module, but with template-specific needles and probes.
    """
    tmpl = TEMPLATES[template_name]
    trials = []

    for ctx_len in CONTEXT_LENGTHS:
        for depth in DEPTHS:
            for trial_idx in range(n_per):
                if template_name == "name":
                    secret = rng.choice(AGENT_NAMES)
                else:
                    secret = f"{rng.integers(1000, 9999)}"

                needle_text = tmpl["needle"](secret)
                probe_prefix, answer_str = tmpl["probe"](secret)

                needle_ids = tokenizer.encode(needle_text, add_special_tokens=False)
                probe_ids = tokenizer.encode(probe_prefix, add_special_tokens=False)
                answer_ids = tokenizer.encode(answer_str, add_special_tokens=False)

                overhead = len(needle_ids) + len(probe_ids) + len(answer_ids)
                available = ctx_len - overhead

                doc_idx = int(rng.integers(len(docs)))
                doc = docs[doc_idx]
                start = int(rng.integers(0, max(1, len(doc) - available)))
                haystack = doc[start:start + available]

                insert_pos = int(depth * (len(haystack) - len(needle_ids)))
                insert_pos = max(1, min(insert_pos, len(haystack) - len(needle_ids) - 1))

                full_ids = haystack[:insert_pos] + needle_ids + haystack[insert_pos:]
                full_ids = full_ids[:ctx_len - len(probe_ids) - len(answer_ids)]
                full_ids = full_ids + probe_ids + answer_ids

                trials.append({
                    "ctx_len": ctx_len,
                    "depth": depth,
                    "full_ids": full_ids,
                    "answer_ids": answer_ids,
                    "needle_pos": (insert_pos, insert_pos + len(needle_ids)),
                    "template": template_name,
                    "secret": secret,
                })
    return trials


def build_haste(base_model, device, tokenizer):
    """Build HASTE with LoRA r4 checkpoint (same as main eval)."""
    from models.haste_model import HASTEModel
    from models.retention import TokenRetainer, LearnedTokenScorer
    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=4, lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_config)

    haste = HASTEModel(
        base_model=peft_model,
        encoder_type="mean_pool",
        accumulator_type="neural_memory",
        injector_type="prepend_hybrid",
        position_scheme="inherited_rope",
        num_state_tokens=64,
        chunk_size=CHUNK_SIZE,
        extraction_layer="final",
    )
    haste.reencode_retained = True
    haste.reencode_layers = 14
    haste.reencode_full_context = True

    scorer_path = HASTE_ROOT / "checkpoints" / "learned_token_scorer_clean.pt"
    scorer = LearnedTokenScorer(hidden_dim=1536, bottleneck=256)
    scorer.load_state_dict(torch.load(scorer_path, map_location="cpu", weights_only=True))
    scorer = scorer.to(device=device, dtype=DTYPE).eval()

    retainer = TokenRetainer(max_retained=256, strategy="learned")
    retainer._tokenizer = tokenizer
    retainer.learned_scorer = scorer
    haste.token_retainer = retainer

    haste.enable_two_lane(use_type_embeddings=True, use_gist_gate=True)

    ckpt_path = HASTE_ROOT / "checkpoints" / "two_lane_lora_r4.pt"
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    missing, unexpected = haste.load_state_dict(state_dict, strict=False)
    print(f"  HASTE loaded: {len(state_dict)} keys, {len(missing)} missing")

    haste = haste.to(device=device, dtype=DTYPE)
    haste.eval()
    return haste


@torch.no_grad()
def eval_trial_haste(model, trial, device):
    """Run one NIAH trial through HASTE, return exact match (0/1)."""
    full_ids = trial["full_ids"]
    answer_ids = trial["answer_ids"]
    needle_pos = trial["needle_pos"]
    has_retainer = hasattr(model, 'token_retainer') and model.token_retainer is not None

    sequence = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
    seq_len = sequence.shape[1]
    state = model.init_state(1, device=device)
    ret_ids = ret_pos = ret_sc = None

    num_prefix = max(0, (seq_len - CHUNK_SIZE) // CHUNK_SIZE)
    for c in range(num_prefix):
        chunk = sequence[:, c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
        logits, state, loss_mask = model.forward_chunk(
            chunk, state, chunk_idx=c,
            retained_ids=ret_ids, retained_positions=ret_pos,
        )
        if has_retainer:
            needs_h = model.token_retainer.strategy in (
                "learned", "recon_error", "state_dissim", "span_recon",
                "leverage", "passage_anomaly",
            )
            ch = model._extract_hidden_states(chunk) if needs_h else None
            ni, np_, ns = model.token_retainer.score_and_select(
                chunk, chunk_start_pos=c * CHUNK_SIZE,
                logits=logits, loss_mask=loss_mask,
                hidden_states=ch, state=state,
                needle_positions=needle_pos,
            )
            ret_ids, ret_pos, ret_sc = model.token_retainer.merge_buffer(
                ret_ids, ret_pos, ret_sc, ni, np_, ns,
            )

    # Full-context re-encoding
    if has_retainer and ret_pos is not None and num_prefix > 0:
        all_prefix = sequence[:, :num_prefix * CHUNK_SIZE]
        retained_embeds = model._reencode_with_full_context(
            all_prefix, ret_pos, num_layers=14)
    else:
        retained_embeds = None

    last_start = num_prefix * CHUNK_SIZE
    last_chunk = sequence[:, last_start:]
    actual_len = last_chunk.shape[1]

    if actual_len < CHUNK_SIZE:
        pad = CHUNK_SIZE - actual_len
        last_chunk = torch.cat([
            last_chunk,
            torch.zeros(1, pad, dtype=torch.long, device=device),
        ], dim=1)
    elif actual_len > CHUNK_SIZE:
        overflow = actual_len - CHUNK_SIZE
        last_chunk = last_chunk[:, overflow:]
        actual_len = CHUNK_SIZE

    if retained_embeds is not None:
        logits, state, loss_mask = model.forward_chunk(
            last_chunk, state, chunk_idx=num_prefix,
            retained_ids=ret_ids, retained_positions=ret_pos,
            _precomputed_retained_embeds=retained_embeds,
        )
    else:
        logits, state, loss_mask = model.forward_chunk(
            last_chunk, state, chunk_idx=num_prefix,
            retained_ids=ret_ids, retained_positions=ret_pos,
        )

    chunk_positions = loss_mask[0].nonzero(as_tuple=True)[0]
    n_ans = len(answer_ids)
    n_correct = sum(
        1 for j in range(n_ans)
        if logits[0, chunk_positions[actual_len - n_ans + j - 1]].argmax().item() == answer_ids[j]
    )
    return int(n_correct == n_ans)


@torch.no_grad()
def eval_trial_teacher_forcing(model, trial, device):
    """Run one NIAH trial with teacher forcing on full context (baseline)."""
    full_ids = trial["full_ids"]
    answer_ids = trial["answer_ids"]
    input_ids = torch.tensor([full_ids], device=device)
    outputs = model(input_ids=input_ids)
    logits = outputs.logits[0]
    n_ans = len(answer_ids)
    n_correct = sum(
        1 for j in range(n_ans)
        if logits[-(n_ans - j) - 1].argmax().item() == answer_ids[j]
    )
    return int(n_correct == n_ans)


def build_result(trials, scores):
    result = {"overall": float(np.mean(scores)), "n": len(scores)}
    for ctx_len in CONTEXT_LENGTHS:
        key = f"niah_{ctx_len // 1024}k"
        mask = [i for i, t in enumerate(trials) if t["ctx_len"] == ctx_len]
        result[key] = float(np.mean([scores[i] for i in mask])) if mask else 0.0
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--templates", type=str, default=",".join(TEMPLATES.keys()))
    parser.add_argument("--skip-full-context", action="store_true",
                        help="Skip full-context baseline (faster)")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    template_names = args.templates.split(",")
    rng = np.random.default_rng(args.seed)

    print(f"Templates: {template_names}")
    print(f"Trials per (ctx_len, depth): {args.n_per}")
    total = len(CONTEXT_LENGTHS) * len(DEPTHS) * args.n_per
    print(f"Total trials per template: {total}")

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)

    print("Loading PG19 docs...")
    docs = load_pg19_docs(tokenizer, num_docs=50, min_token_len=CHUNK_SIZE * NUM_CHUNKS)
    print(f"  Loaded {len(docs)} documents")

    # Generate all trials
    all_trials = {}
    for tmpl_name in template_names:
        tmpl_rng = np.random.default_rng(args.seed)
        trials = generate_trials(docs, tokenizer, tmpl_rng, tmpl_name, n_per=args.n_per)
        all_trials[tmpl_name] = trials
        print(f"  {tmpl_name}: {len(trials)} trials — {TEMPLATES[tmpl_name]['desc']}")

    results = {}

    # ── Full context baseline (optional) ──
    if not args.skip_full_context:
        print("\nLoading base model for full-context baseline...")
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        base_model.eval()

        for tmpl_name in template_names:
            trials = all_trials[tmpl_name]
            print(f"\n  Full context on {tmpl_name}...")
            t0 = time.time()
            scores = [eval_trial_teacher_forcing(base_model, t, DEVICE) for t in trials]
            elapsed = time.time() - t0
            res = build_result(trials, scores)
            print(f"    EM={res['overall']:.3f} ({elapsed:.1f}s)")
            results[f"{tmpl_name}/full_context"] = res

        del base_model
        torch.cuda.empty_cache()

    # ── HASTE LoRA ──
    print("\nLoading HASTE LoRA r4...")
    haste_base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
    haste_base.eval()
    haste = build_haste(haste_base, DEVICE, tokenizer)

    for tmpl_name in template_names:
        trials = all_trials[tmpl_name]
        print(f"\n  HASTE LoRA on {tmpl_name}...")
        t0 = time.time()
        scores = [eval_trial_haste(haste, t, DEVICE) for t in trials]
        elapsed = time.time() - t0
        res = build_result(trials, scores)
        print(f"    EM={res['overall']:.3f} ({elapsed:.1f}s)")
        results[f"{tmpl_name}/haste_lora"] = res

    del haste, haste_base
    torch.cuda.empty_cache()

    # ── Summary ──
    print("\n" + "=" * 70)
    print("SELECTOR GENERALIZATION SUMMARY")
    print("=" * 70)

    header = f"{'Template':<15} {'HASTE':<10} {'Full':<10} {'4K':<8} {'8K':<8} {'16K':<8}"
    print(header)
    print("-" * len(header))
    for tmpl_name in template_names:
        haste_res = results.get(f"{tmpl_name}/haste_lora", {})
        full_res = results.get(f"{tmpl_name}/full_context", {})
        row = (f"{tmpl_name:<15} "
               f"{haste_res.get('overall', 0):<10.3f} "
               f"{full_res.get('overall', 0):<10.3f} "
               f"{haste_res.get('niah_4k', 0):<8.3f} "
               f"{haste_res.get('niah_8k', 0):<8.3f} "
               f"{haste_res.get('niah_16k', 0):<8.3f}")
        print(row)

    # Save
    out_path = HASTE_ROOT / "paper_results_selector_generalization.json"
    save_data = {
        "results": results,
        "_meta": {
            "templates": {k: TEMPLATES[k]["desc"] for k in template_names},
            "n_per": args.n_per,
            "seed": args.seed,
            "context_lengths": CONTEXT_LENGTHS,
            "depths": DEPTHS,
            "model": BASE_MODEL_ID,
        }
    }
    with open(out_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
