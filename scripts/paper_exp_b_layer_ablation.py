#!/usr/bin/env python3
"""
Paper Experiment B: Extraction layer ablation for the learned selector.

Tests which decoder layer's hidden states produce the best selector.
Trains a fresh MLP at each extraction layer (7, 14, 21, 28) and evaluates
on RULER NIAH.

This answers: do earlier/later layers provide better features for
distinguishing injected facts from context?
"""

import json
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from constants import BASE_MODEL_ID, MODELS_CACHE, PRECISION, SEED
from models.haste_model import HASTEModel
from models.retention import TokenRetainer, LearnedTokenScorer
from evaluation.ruler import run_ruler_niah
from training.train_selector import NeedleDetectionDataset

EXTRACTION_LAYERS = [7, 14, 21, 28]
NUM_TRAIN_EXAMPLES = 2000
NUM_EPOCHS = 20
NIAH_EXAMPLES = 20
NIAH_LENGTHS = [4096, 8192, 16384]
NIAH_DEPTHS = [0.1, 0.25, 0.5, 0.75, 0.9]


@torch.no_grad()
def extract_hidden_at_layer(base_model, dataset, target_layer, batch_size=8, device="cuda"):
    """Extract hidden states at a specific layer."""
    inner = getattr(base_model, "model", None)
    if inner is not None and hasattr(inner, "model") and not hasattr(inner, "layers"):
        inner = inner.model

    all_hidden = []
    all_labels = []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    for batch_idx, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        B, S = input_ids.shape
        h = inner.embed_tokens(input_ids)
        pos_ids = torch.arange(S, device=device).unsqueeze(0).expand(B, -1)
        extra_kwargs = {}
        if hasattr(inner, "rotary_emb"):
            extra_kwargs["position_embeddings"] = inner.rotary_emb(h, pos_ids)

        for i in range(target_layer):
            layer_out = inner.layers[i](h, **extra_kwargs)
            h = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        all_hidden.append(h.cpu())
        all_labels.append(batch["labels"])

        if (batch_idx + 1) % 100 == 0:
            print(f"    Extracted {(batch_idx+1)*batch_size}/{len(dataset)}")

    return torch.cat(all_hidden, dim=0).float(), torch.cat(all_labels, dim=0)


def train_quick_selector(hidden_states, labels, hidden_dim, num_epochs=20, device="cuda"):
    """Quick MLP training, returns best F1 and trained scorer."""
    scorer = LearnedTokenScorer(hidden_dim=hidden_dim, bottleneck=256).to(device)
    N, C, D = hidden_states.shape
    n_train = int(0.9 * N)
    train_h, train_l = hidden_states[:n_train], labels[:n_train]
    val_h, val_l = hidden_states[n_train:], labels[n_train:]

    optimizer = torch.optim.AdamW(scorer.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    pw = torch.tensor([50.0], device=device)
    best_f1 = 0.0
    best_state = None
    batch_size = 32

    for epoch in range(num_epochs):
        scorer.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            h = train_h[idx].to(device)
            l = train_l[idx].to(device)
            scores = scorer(h)
            loss = F.binary_cross_entropy_with_logits(scores, l, pos_weight=pw)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        scorer.eval()
        with torch.no_grad():
            val_scores = []
            for start in range(0, len(val_h), batch_size):
                h = val_h[start:start + batch_size].to(device)
                val_scores.append(scorer(h).cpu())
            val_scores = torch.cat(val_scores, dim=0)
            preds = (val_scores > 0).float()
            tp = ((preds == 1) & (val_l == 1)).sum().item()
            fp = ((preds == 1) & (val_l == 0)).sum().item()
            fn = ((preds == 0) & (val_l == 1)).sum().item()
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in scorer.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            print(f"    Epoch {epoch+1}/{num_epochs}: F1={f1:.3f} P={precision:.3f} R={recall:.3f}")

    if best_state is not None:
        scorer.load_state_dict(best_state)
    return scorer, best_f1


def main():
    print("=" * 70)
    print("PAPER EXPERIMENT B: Extraction Layer Ablation")
    print("=" * 70)

    torch.manual_seed(SEED)
    random.seed(SEED)
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("\n[1/3] Generating training data...")
    t0 = time.time()
    dataset = NeedleDetectionDataset(tokenizer, num_examples=NUM_TRAIN_EXAMPLES)
    print(f"  {len(dataset)} chunks, {time.time()-t0:.1f}s")

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True
    ).to(device)
    base_model.eval()

    results = []

    for layer in EXTRACTION_LAYERS:
        print(f"\n[2/3] Layer {layer}: extracting hidden states...")
        t0 = time.time()
        hidden, labels = extract_hidden_at_layer(base_model, dataset, layer, device=device)
        print(f"  Shape: {hidden.shape}, Time: {time.time()-t0:.1f}s")

        print(f"  Training selector on layer {layer} features...")
        t0 = time.time()
        scorer, best_f1 = train_quick_selector(hidden, labels, hidden.shape[-1],
                                                num_epochs=NUM_EPOCHS, device=device)
        print(f"  Best F1: {best_f1:.3f}, Time: {time.time()-t0:.1f}s")

        # NIAH eval — need a HASTE model with extraction at this specific layer
        print(f"  Evaluating on RULER NIAH...")
        t0 = time.time()

        haste = HASTEModel(
            base_model=base_model,
            encoder_type="mean_pool",
            accumulator_type="neural_memory",
            injector_type="prepend_hybrid",
            position_scheme="inherited_rope",
            num_state_tokens=64,
            chunk_size=2048,
            extraction_layer="final",  # forward pass uses final, but selector uses its own layer
        ).to(device=device, dtype=dtype)

        # Override extraction layer for the selector's hidden state extraction
        haste.extraction_layer_idx = layer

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
        elapsed = time.time() - t0

        result = {
            "extraction_layer": layer,
            "best_val_f1": round(best_f1, 4),
            **niah,
            "elapsed_s": round(elapsed, 1),
        }
        results.append(result)
        print(f"  NIAH: {niah['niah_overall']:.3f} ({elapsed:.0f}s)")

    print("\n" + "=" * 70)
    print("LAYER ABLATION RESULTS")
    print("=" * 70)
    print(f"{'Layer':>6} {'Val F1':>8} {'4K':>8} {'8K':>8} {'16K':>8} {'Overall':>8}")
    print("-" * 48)
    for r in results:
        print(f"{r['extraction_layer']:>6} {r['best_val_f1']:>8.3f} "
              f"{r['niah_4k']:>8.3f} {r['niah_8k']:>8.3f} {r['niah_16k']:>8.3f} "
              f"{r['niah_overall']:>8.3f}")

    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "paper_results_b_layer_ablation.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
