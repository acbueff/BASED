"""
Composite reward functions for HASTE evaluation.

Proxy reward (Phase 0-2) and full reward (Phase 5+) combine
individual metrics into a single scalar used by the search loop.
"""

from typing import Dict


def compute_proxy_reward(
    metrics: Dict[str, float],
    weights: Dict[str, float],
    max_encoder_param_ratio: float = 0.10,
) -> float:
    """
    Compute the proxy reward from evaluation metrics.

    Formula:
        reward = 0.50 * synthetic_recall
               + 0.30 * context_recovery
               + 0.20 * throughput_ratio

    Hard constraint: if encoder_param_ratio > max_encoder_param_ratio,
    the reward is forced to 0.0.

    Args:
        metrics: Dict with at least 'synthetic_recall', 'context_recovery',
                 'throughput_ratio'.  May also contain 'encoder_param_ratio'.
        weights: Dict mapping metric names to weights.  Expected keys:
                 'synthetic_recall', 'context_recovery', 'throughput'.
        max_encoder_param_ratio: Hard ceiling on encoder parameters as a
                                 fraction of base model parameters.

    Returns:
        Float in [0, 1].
    """
    # Hard constraint check
    encoder_ratio = metrics.get("encoder_param_ratio", 0.0)
    if encoder_ratio > max_encoder_param_ratio:
        return 0.0

    reward = (
        weights.get("synthetic_recall", 0.50) * metrics.get("synthetic_recall", 0.0)
        + weights.get("context_recovery", 0.30) * metrics.get("context_recovery", 0.0)
        + weights.get("throughput", 0.20) * metrics.get("throughput_ratio", 0.0)
    )

    return max(0.0, min(1.0, reward))


def compute_full_reward(
    metrics: Dict[str, float],
    weights: Dict[str, float],
) -> float:
    """
    Compute the full reward from comprehensive evaluation metrics.

    Intended for Phase 5+ when RULER, HELMET, LongBench, and Icelandic
    benchmarks are available.

    Formula (using default full weights):
        reward = 0.50 * ruler_128k
               + 0.20 * secondary
               + 0.15 * icelandic
               + 0.10 * context_recovery
               + 0.05 * throughput

    Args:
        metrics: Dict with all relevant metric keys.
        weights: Dict mapping metric names to weights.

    Returns:
        Float in [0, 1].
    """
    reward = 0.0
    for key, weight in weights.items():
        # Map 'throughput' weight key to 'throughput_ratio' metric key
        metric_key = "throughput_ratio" if key == "throughput" else key
        reward += weight * metrics.get(metric_key, 0.0)

    return max(0.0, min(1.0, reward))
