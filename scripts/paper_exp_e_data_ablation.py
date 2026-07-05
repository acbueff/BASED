#!/usr/bin/env python3
"""
Paper Experiment E: Training data size ablation for the selector.

How much training data does the selector need? Tests:
  100, 250, 500, 1000, 2000 training examples.

Each trains a fresh MLP and evaluates on RULER NIAH.
Shows the data efficiency of the approach.
"""

import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer
from evaluation.ruler import run_ruler_niah
from training.train_selector import NeedleDetectionDataset


DATA_SIZES = [100, 250, 500, 1000, 2000]
NUM_EPOCHS = 20
NIAH_EXAMPLES = 20
NIAH_LENGTHS = [4096, 8192, 16384]
NIAH_DEPTHS = [0.1, 0.25, 0.5, 0.75, 0.9]


@torch.no_grad()
def extract_hidden_states(base_model, dataset, batch_size=8, device="cuda"):
    inner = getattr(base_model, "model", None)
    if inner is not None and hasattr(inner, "model") and not hasattr(inner, "layers"):
        inner = inner.model

    all_hidden, all_labels = [], []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    num_layers = len(inner.layers)

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        B, S = input_ids.shape
        h = inner.embed_tokens(input_ids)
        pos_ids = torch.arange(S, device=device).unsqueeze(0).expand(B, -1)
        extra_kwargs = {}
        if hasattr(inner, "rotary_emb"):
            extra_kwargs["position_embeddings"] = inner.rotary_emb(h, pos_ids)
        for i in range(num_layers):
            layer_out = inner.layers[i](h, **extra_kwargs)
            h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
        all_hidden.append(h.cpu())
        all_labels.append(batch["labels"])

    return torch.cat(all_hidden, dim=0).float(), torch.cat(all_labels, dim=0)


def train_selector(hidden_states, labels, hidden_dim, num_epochs=20, device="cuda"):
    scorer = LearnedTokenScorer(hidden_dim=hidden_dim, bottleneck=256).to(device)
    N = hidden_states.shape[0]
    n_train = int(0.9 * N)
    train_h, train_l = hidden_states[:n_train], labels[:n_train]
    val_h, val_l = hidden_states[n_train:], labels[n_train:]

    optimizer = torch.optim.AdamW(scorer.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    pw = torch.tensor([50.0], device=device)
    best_f1, best_state = 0.0, None
    batch_size = 32

    for epoch in range(num_epochs):
        scorer.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            h, l = train_h[idx].to(device), train_l[idx].to(device)
            loss = F.binary_cross_entropy_with_logits(scorer(h), l, pos_weight=pw)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        scorer.eval()
        with torch.no_grad():
            vs = torch.cat([scorer(val_h[s:s+batch_size].to(device)).cpu()
                           for s in range(0, len(val_h), batch_size)], dim=0)
            preds = (vs > 0).float()
            tp = ((preds == 1) & (val_l == 1)).sum().item()
            fp = ((preds == 1) & (val_l == 0)).sum().item()
            fn = ((preds == 0) & (val_l == 1)).sum().item()
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            f1 = 2*p*r / max(p+r, 1e-8)

        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in scorer.state_dict().items()}

    if best_state:
        scorer.load_state_dict(best_state)
    return scorer, best_f1


def main():
    print("=" * 70)
    print("PAPER EXPERIMENT E: Training Data Size Ablation")
    print("=" * 70)

    torch.manual_seed(SEED)
    random.seed(SEED)
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True
    ).to(device)
    base_model.eval()

    # Generate the largest dataset, then subsample
    print("\n[1/3] Generating training data (max size)...")
    t0 = time.time()
    full_dataset = NeedleDetectionDataset(tokenizer, num_examples=max(DATA_SIZES))
    print(f"  {len(full_dataset)} chunks, {time.time()-t0:.1f}s")

    print("\n[2/3] Extracting hidden states...")
    t0 = time.time()
    all_hidden, all_labels = extract_hidden_states(base_model, full_dataset, device=device)
    print(f"  Shape: {all_hidden.shape}, Time: {time.time()-t0:.1f}s")

    results = []

    for n_train in DATA_SIZES:
        print(f"\n[3/3] Training with n={n_train}...")
        t0 = time.time()

        h_sub = all_hidden[:n_train]
        l_sub = all_labels[:n_train]

        scorer, best_f1 = train_selector(h_sub, l_sub, h_sub.shape[-1],
                                          num_epochs=NUM_EPOCHS, device=device)
        train_time = time.time() - t0
        print(f"  F1={best_f1:.3f}, Train time: {train_time:.1f}s")

        # NIAH eval
        print(f"  NIAH eval...")
        t0 = time.time()
        haste = HASTEModel(
            base_model=base_model,
            encoder_type="mean_pool",
            accumulator_type="neural_memory",
            injector_type="prepend_hybrid",
            position_scheme="inherited_rope",
            num_state_tokens=64,
            chunk_size=2048,
            extraction_layer="final",
        ).to(device=device, dtype=dtype)

        retainer = TokenRetainer(max_retained=256, strategy="learned")
        retainer._tokenizer = tokenizer
        retainer.learned_scorer = scorer.to(device=device, dtype=dtype)
        haste.token_retainer = retainer
        haste.reencode_retained = True
        haste.reencode_layers = 14

        niah = run_ruler_niah(
            haste, tokenizer,
            context_lengths=NIAH_LENGTHS,
            num_examples=NIAH_EXAMPLES,
            depths=NIAH_DEPTHS,
        )
        eval_time = time.time() - t0

        result = {
            "n_train": n_train,
            "best_val_f1": round(best_f1, 4),
            **niah,
            "train_time_s": round(train_time, 1),
            "eval_time_s": round(eval_time, 1),
        }
        results.append(result)
        print(f"  NIAH: {niah['niah_overall']:.3f} ({eval_time:.0f}s)")

    print("\n" + "=" * 70)
    print("DATA SIZE ABLATION RESULTS")
    print("=" * 70)
    print(f"{'N':>6} {'Val F1':>8} {'4K':>8} {'8K':>8} {'16K':>8} {'Overall':>8}")
    print("-" * 48)
    for r in results:
        print(f"{r['n_train']:>6} {r['best_val_f1']:>8.3f} "
              f"{r['niah_4k']:>8.3f} {r['niah_8k']:>8.3f} {r['niah_16k']:>8.3f} "
              f"{r['niah_overall']:>8.3f}")

    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "paper_results_e_data_ablation.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
