"""
HASTE Pipeline — MUTABLE autoresearch sandbox.
This is the ONLY file the autoresearch agent modifies.

SECTION 1: All tunable configuration (top of file).
SECTION 2: build_and_train() entry point called by prepare.py.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# SECTION 1: CONFIGURATION — All tunables live here
# ============================================================

# --- Model Scale ---
MODEL_SIZE = "1.5B"  # "1.5B", "7B" — overrides BASE_MODEL_ID from constants

# --- Ablation A: Encoder Architecture ---
ENCODER_TYPE = "mean_pool"  # perceiver, ssm, mean_pool, sparse_select, linear_attention, lm_encoder

# --- Ablation B: State Accumulator ---
ACCUMULATOR_TYPE = "neural_memory"  # gru_gate, attention_merge, additive_ln, gated_delta, identity, neural_memory, multi_timescale

# --- Ablation C: Injection Adapter ---
INJECTOR_TYPE = "prepend_soft"  # prepend_soft, prepend_kv, lora_cross, gated_cross, multi_layer, interleaved_soft, kv_per_layer, prepend_hybrid

# --- Ablation D: Position Scheme ---
POSITION_SCHEME = "inherited_rope"  # inherited_rope, relative_window, epl, learned_embed, nope, implicit_temporal

# --- Ablation E: Compression Ratio ---
NUM_STATE_TOKENS = 64  # m: 4, 8, 16, 32, 64

# --- Ablation G: Chunk Size ---
CHUNK_SIZE = 2048  # C: 512, 1024, 2048

# --- Ablation H: Extraction Layer ---
EXTRACTION_LAYER = "final"  # embed, quarter, half, three_quarter, final

# --- Ablation F: Loss Weights ---
ALPHA_RECONSTRUCTION = 0.0  # 0.0, 0.1, 0.5, 1.0
BETA_CONTRASTIVE = 0.0  # 0.0, 0.1, 0.5, 1.0
GAMMA_KL_DISTILLATION = 0.0  # 0.0, 0.1, 0.5, 1.0
DELTA_SELF_STUDY = 0.0  # 0.0, 0.1, 0.5, 1.0 — full-context distillation weight

# --- Training ---
LEARNING_RATE = 1e-4  # 1e-5 to 1e-3
BATCH_SIZE = 2  # 2, 4, 8
GRADIENT_ACCUMULATION = 8  # 4, 8, 16
TOTAL_TRAIN_STEPS = 2000  # 100, 500, 1000, 2000, 5000, 10000

# --- Curriculum ---
CURRICULUM_ENABLED = False
CURRICULUM_STAGES = [2, 4, 8, 16, 32]
NUM_CHUNKS = 4  # fixed num chunks when curriculum is disabled

# --- Seed ---
SEED_OFFSET = 0  # 0, 1, 2 — added to base SEED for multi-seed runs

# --- Ablation I: Training Languages ---
TRAIN_LANGUAGES = ["en"]  # ["en"], ["en", "de", "sv"], ["en", "de", "sv", "is", "fo"]

# --- Ablation J: LoRA Fine-tuning (Stage 2) ---
STAGE2_ENABLED = False
LORA_RANK = 8  # 4, 8, 16, 32
LORA_ALPHA = 16  # 8, 16, 32, 64
LORA_TARGET_MODULES = "q_v"  # q_v, q_k_v, all_linear

# --- Ablation K: Token Retention (Hybrid) ---
RETENTION_ENABLED = False
MAX_RETAINED_TOKENS = 256  # k: 64, 128, 256, 512
RETENTION_STRATEGY = "surprise"  # surprise, uniform, ner, learned, ner_plus_surprise
REENCODE_RETAINED = False  # Re-encode retained tokens through L decoder layers before prepend
REENCODE_LAYERS = 14  # Number of decoder layers for re-encoding (half = 14 for Qwen2.5-1.5B)
REENCODE_FULL_CONTEXT = False  # Re-encode ALL prefix tokens together (not just selected k in isolation)

# --- Phase 6: Needle-Augmented Training Loss (NATL) ---
EPSILON_NEEDLE = 0.0  # 0.0, 0.1, 0.3, 0.5
NEEDLE_TYPE = "numeric"  # "numeric", "factual", "mixed"
NEEDLE_CHUNK_RANGE = "early"  # "early", "any", "first_only"

# --- Phase 6: State Token Diversity Regularisation (STDR) ---
ZETA_DIVERSITY = 0.0  # 0.0, 0.01, 0.1, 0.5
DIVERSITY_TYPE = "cosine"  # "cosine", "dpp"
DIVERSITY_THRESHOLD = 0.3  # 0.0, 0.3, 0.5 (cosine type only)

# --- Phase 6: Selective Layer LoRA (SLL) ---
SELECTIVE_LORA_ENABLED = False
SELECTIVE_LORA_LAYERS = "early_4"  # "early_4", "early_7", "early_14", "late_4"
SELECTIVE_LORA_RANK = 8  # 4, 8, 16
SELECTIVE_LORA_ALPHA = 16  # typically 2 * rank

# --- Phase 6: Multi-Model ---
MODEL_ID_OVERRIDE = None  # Set to HF model ID string to override MODEL_SIZE

# --- Eval Mode ---
EVAL_MODE = "quick"  # quick, full

# --- Encoder-specific hyperparameters ---
ENCODER_MLP_HIDDEN_FACTOR = 2
PERCEIVER_NUM_HEADS = 8
PERCEIVER_NUM_LAYERS = 2
SSM_STATE_DIM = 64
SPARSE_SELECT_TOP_K = 32

# --- Accumulator-specific ---
GRU_HIDDEN_FACTOR = 2
ATTENTION_MERGE_HEADS = 4
ATTENTION_MERGE_LAYERS = 2

# --- Injector-specific ---
LORA_CROSS_EVERY_N = 4
GATED_CROSS_INIT_SCALE = 0.0
MULTI_LAYER_INTERVAL = 7


# ============================================================
# SECTION 2: BUILD AND TRAIN
# ============================================================

def get_config_dict():
    """Return all SECTION 1 config as a dict for logging and hashing."""
    return {
        "model_size": MODEL_SIZE,
        "encoder_type": ENCODER_TYPE,
        "accumulator_type": ACCUMULATOR_TYPE,
        "injector_type": INJECTOR_TYPE,
        "position_scheme": POSITION_SCHEME,
        "num_state_tokens": NUM_STATE_TOKENS,
        "chunk_size": CHUNK_SIZE,
        "extraction_layer": EXTRACTION_LAYER,
        "alpha_reconstruction": ALPHA_RECONSTRUCTION,
        "beta_contrastive": BETA_CONTRASTIVE,
        "gamma_kl_distillation": GAMMA_KL_DISTILLATION,
        "delta_self_study": DELTA_SELF_STUDY,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation": GRADIENT_ACCUMULATION,
        "total_train_steps": TOTAL_TRAIN_STEPS,
        "curriculum_enabled": CURRICULUM_ENABLED,
        "curriculum_stages": CURRICULUM_STAGES,
        "num_chunks": NUM_CHUNKS,
        "train_languages": TRAIN_LANGUAGES,
        "stage2_enabled": STAGE2_ENABLED,
        "lora_rank": LORA_RANK,
        "retention_enabled": RETENTION_ENABLED,
        "max_retained_tokens": MAX_RETAINED_TOKENS,
        "retention_strategy": RETENTION_STRATEGY,
        "reencode_retained": REENCODE_RETAINED,
        "reencode_layers": REENCODE_LAYERS,
        "reencode_full_context": REENCODE_FULL_CONTEXT,
        "epsilon_needle": EPSILON_NEEDLE,
        "needle_type": NEEDLE_TYPE,
        "zeta_diversity": ZETA_DIVERSITY,
        "diversity_type": DIVERSITY_TYPE,
        "diversity_threshold": DIVERSITY_THRESHOLD,
        "selective_lora_enabled": SELECTIVE_LORA_ENABLED,
        "selective_lora_layers": SELECTIVE_LORA_LAYERS,
        "selective_lora_rank": SELECTIVE_LORA_RANK,
        "model_id_override": MODEL_ID_OVERRIDE or "",
        "eval_mode": EVAL_MODE,
        "seed_offset": SEED_OFFSET,
    }


def build_and_train(mode="quick"):
    """
    Entry point called by prepare.py.

    Args:
        mode: "smoke", "quick", or "full"

    Returns:
        dict with keys: model, tokenizer, training_metrics, config
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from constants import (
        BASE_MODEL_ID,
        SCALE_MODEL_ID,
        PRECISION,
        SEED,
        SMOKE_TRAIN_STEPS,
        SMOKE_CHUNK_SIZE,
        SMOKE_NUM_CHUNKS,
        MODELS_CACHE,
    )
    from models.haste_model import HASTEModel
    from training.trainer import HASTETrainer
    from training.losses import HasteLossComputer
    from training.curriculum import CurriculumScheduler
    from training.data_loader import create_overfit_loader, create_pg19_loader

    effective_seed = SEED + SEED_OFFSET
    torch.manual_seed(effective_seed)

    # Resolve model ID from MODEL_SIZE config or override
    if MODEL_ID_OVERRIDE:
        model_id = MODEL_ID_OVERRIDE
    elif MODEL_SIZE == "7B":
        model_id = SCALE_MODEL_ID
    else:
        model_id = BASE_MODEL_ID

    # Determine training params based on mode
    if mode == "smoke":
        train_steps = SMOKE_TRAIN_STEPS
        chunk_size = SMOKE_CHUNK_SIZE
        num_chunks = SMOKE_NUM_CHUNKS
        batch_size = 2
    else:
        train_steps = TOTAL_TRAIN_STEPS
        chunk_size = CHUNK_SIZE
        num_chunks = NUM_CHUNKS
        batch_size = BATCH_SIZE

    # Load base model + tokenizer
    dtype = torch.bfloat16 if PRECISION == "bfloat16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, cache_dir=MODELS_CACHE, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        cache_dir=MODELS_CACHE,
        dtype=dtype,
        trust_remote_code=True,
    ).to("cuda")
    base_model.eval()

    # Apply LoRA to decoder (Stage 2 mode) OR build LM encoder (500xCompressor mode)
    encoder_lm = None
    if ENCODER_TYPE == "lm_encoder":
        # 500xCompressor-style: LoRA on a SEPARATE encoder copy, decoder stays frozen
        from peft import LoraConfig, get_peft_model
        encoder_lm = AutoModelForCausalLM.from_pretrained(
            model_id, cache_dir=MODELS_CACHE, dtype=dtype, trust_remote_code=True,
        ).to("cuda")
        target_map = {
            "q_v": ["q_proj", "v_proj"],
            "q_k_v": ["q_proj", "k_proj", "v_proj"],
            "all_linear": ["q_proj", "k_proj", "v_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj"],
        }
        lora_config = LoraConfig(
            r=LORA_RANK, lora_alpha=LORA_ALPHA,
            target_modules=target_map.get(LORA_TARGET_MODULES, ["q_proj", "v_proj"]),
            lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        )
        encoder_lm = get_peft_model(encoder_lm, lora_config)
        encoder_lm.print_trainable_parameters()
    elif STAGE2_ENABLED:
        # Standard LoRA on the decoder
        from peft import LoraConfig, get_peft_model
        target_map = {
            "q_v": ["q_proj", "v_proj"],
            "q_k_v": ["q_proj", "k_proj", "v_proj"],
            "all_linear": ["q_proj", "k_proj", "v_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj"],
        }
        lora_config = LoraConfig(
            r=LORA_RANK, lora_alpha=LORA_ALPHA,
            target_modules=target_map.get(LORA_TARGET_MODULES, ["q_proj", "v_proj"]),
            lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        )
        base_model = get_peft_model(base_model, lora_config)
        base_model.print_trainable_parameters()

    # Apply selective layer LoRA (Phase 6)
    if SELECTIVE_LORA_ENABLED and not STAGE2_ENABLED and ENCODER_TYPE != "lm_encoder":
        from peft import LoraConfig, get_peft_model
        layer_map = {
            "early_4": list(range(4)),
            "early_7": list(range(7)),
            "early_14": list(range(14)),
            "late_4": list(range(base_model.config.num_hidden_layers - 4,
                                 base_model.config.num_hidden_layers)),
        }
        sll_layers = layer_map.get(SELECTIVE_LORA_LAYERS, list(range(4)))
        sll_targets = ["q_proj", "v_proj"]
        sll_config = LoraConfig(
            r=SELECTIVE_LORA_RANK,
            lora_alpha=SELECTIVE_LORA_ALPHA,
            target_modules=sll_targets,
            layers_to_transform=sll_layers,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        base_model = get_peft_model(base_model, sll_config)
        base_model.print_trainable_parameters()

    # Build HASTE model
    haste_model = HASTEModel(
        base_model=base_model,
        encoder_type=ENCODER_TYPE,
        accumulator_type=ACCUMULATOR_TYPE,
        injector_type=INJECTOR_TYPE,
        position_scheme=POSITION_SCHEME,
        num_state_tokens=NUM_STATE_TOKENS,
        chunk_size=chunk_size,
        extraction_layer=EXTRACTION_LAYER,
        encoder_kwargs={"mlp_hidden_factor": ENCODER_MLP_HIDDEN_FACTOR},
    ).to(device="cuda", dtype=dtype)

    # Attach encoder LM if using 500xCompressor-style
    if encoder_lm is not None and hasattr(haste_model.encoder, "set_encoder_lm"):
        haste_model.encoder.set_encoder_lm(encoder_lm)

    # Attach token retainer for hybrid architecture
    if RETENTION_ENABLED:
        from models.retention import TokenRetainer, LearnedTokenScorer
        retainer = TokenRetainer(
            max_retained=MAX_RETAINED_TOKENS,
            strategy=RETENTION_STRATEGY,
        )
        retainer._tokenizer = tokenizer
        if RETENTION_STRATEGY == "learned":
            retainer.learned_scorer = LearnedTokenScorer(
                hidden_dim=base_model.config.hidden_size,
            ).to(device="cuda", dtype=dtype)
        haste_model.token_retainer = retainer

    # Enable re-encoding for retained tokens
    haste_model.reencode_retained = REENCODE_RETAINED
    haste_model.reencode_layers = REENCODE_LAYERS
    haste_model.reencode_full_context = REENCODE_FULL_CONTEXT

    # Build data loader
    if mode == "smoke":
        loader = create_overfit_loader(
            chunk_size=chunk_size,
            num_chunks=num_chunks,
            batch_size=batch_size,
            tokenizer=tokenizer,
        )
    else:
        loader = create_pg19_loader(
            chunk_size=chunk_size,
            num_chunks=num_chunks,
            batch_size=batch_size,
            split="validation",
            max_docs=100,
        )

    # Build loss computer
    loss_computer = HasteLossComputer(
        hidden_dim=base_model.config.hidden_size,
        alpha=ALPHA_RECONSTRUCTION,
        beta=BETA_CONTRASTIVE,
        gamma=GAMMA_KL_DISTILLATION,
        zeta=ZETA_DIVERSITY,
        num_state_tokens=NUM_STATE_TOKENS,
        chunk_size=chunk_size,
        diversity_type=DIVERSITY_TYPE,
        diversity_threshold=DIVERSITY_THRESHOLD,
    ).to(device="cuda", dtype=dtype)

    # Build curriculum
    if CURRICULUM_ENABLED:
        curriculum = CurriculumScheduler(CURRICULUM_STAGES)
    else:
        curriculum = CurriculumScheduler([num_chunks])

    # Build needle bank if NATL is active
    needle_bank_instance = None
    if EPSILON_NEEDLE > 0:
        from training.needle_bank import NeedleBank
        needle_bank_instance = NeedleBank(
            tokenizer=tokenizer,
            needle_type=NEEDLE_TYPE,
            seed=effective_seed,
        )

    # Build trainer
    trainer = HASTETrainer(
        model=haste_model,
        data_loader=loader,
        loss_computer=loss_computer,
        curriculum=curriculum,
        lr=LEARNING_RATE,
        max_grad_norm=1.0,
        warmup_steps=min(50, train_steps // 5),
        delta_distill=DELTA_SELF_STUDY,
        epsilon_needle=EPSILON_NEEDLE,
        needle_bank=needle_bank_instance,
        needle_chunk_range=NEEDLE_CHUNK_RANGE,
    )

    # Train
    training_metrics = trainer.train(num_steps=train_steps)

    return {
        "model": haste_model,
        "tokenizer": tokenizer,
        "training_metrics": training_metrics,
        "config": get_config_dict(),
    }
