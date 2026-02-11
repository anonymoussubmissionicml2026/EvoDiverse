

"""Math utilities for Parallel Tempering in symbolic regression."""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def softmax_np(x, temp: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with temperature."""
    z = np.asarray(x, dtype=float) / max(temp, EPS)
    z -= np.max(z)
    p = np.exp(z)
    s = p.sum()
    return p / s if s > 0 and np.isfinite(s) else np.ones_like(p) / len(p)


def softmax_probs(scores, beta: float) -> np.ndarray:
    """
    Softmax(beta * score). Beta plays the role of inverse temperature.
    Higher beta means more exploitation (selecting high scores).
    Lower beta means more exploration (more uniform selection).
    """
    s = np.asarray(scores, dtype=float)
    if s.size == 0:
        return np.array([])
    z = beta * s
    z -= np.max(z)
    ez = np.exp(z)
    probs = ez / np.sum(ez)
    probs = np.clip(probs, 0.0, 1.0)
    ssum = probs.sum()
    return probs / ssum if ssum > 0.0 else np.ones_like(probs) / len(probs)


def safe_log_reward(score: float) -> float:
    """Log of a positive reward-like score with a small floor."""
    return float(np.log(max(float(score), EPS)))


def compute_logA_from_rewards(
    sa: float, 
    sb: float, 
    beta1: float, 
    beta2: float,
    xi: float = 2.5,
) -> float:
    """
    Compute log acceptance probability for PT-style swap.
    
    For PT swap between two replicas with inverse temperatures beta1 and beta2,
    and scores (rewards) sa and sb respectively:
    
    logA = (beta1 - beta2) * xi * (log r(x_b) - log r(x_a))
    
    The xi (ξ) parameter is the Boltzmann constant that can be adaptively tuned
    to keep the swap rate within a target range.
    
    Args:
        sa: Score of candidate from pool A (cold pool)
        sb: Score of candidate from pool B (hot pool)
        beta1: Inverse temperature of pool A
        beta2: Inverse temperature of pool B
        xi: Boltzmann constant (ξ) that scales the temperature difference.
            Higher xi = lower acceptance probability for swaps where cold has better score.
            This parameter is adaptively adjusted to maintain target swap rate.
        
    Returns:
        Log acceptance probability
    """
    return (beta1 - beta2) * xi * (safe_log_reward(-sa) - safe_log_reward(-sb)) ## As scores (-MSE) are always negative and the log of negative is not possible, we need to change direction of inequality from (log(sb)-log(sa)) to (log(-sa)-log)-sb))


def accept_from_logA(logA: float) -> bool:
    """Metropolis accept using log-probability comparison."""
    logu = float(np.log(np.random.rand()))
    return logu <= min(0.0, float(logA))


def percentile_cap(arr: np.ndarray, p_low: float = 5.0, p_high: float = 95.0) -> float:
    """Symmetric clipping magnitude decided by percentiles."""
    pl, ph = np.percentile(arr, [p_low, p_high])
    return float(max(abs(pl), abs(ph), 1.0))


def scale_logw_for_01(logw: np.ndarray, clip_c: float = 2.0, scale_k: float = 0.2,
                      keep_zero_center: bool = True) -> np.ndarray:
    """
    Clamp logw to [-clip_c, clip_c], then linearly map to [-scale_k, +scale_k].
    This keeps reweight impact bounded for scores ~ O(1).
    """
    lw = np.clip(logw, -clip_c, clip_c)
    if keep_zero_center:
        return (lw / max(clip_c, 1e-12)) * scale_k
    return (lw / max(clip_c, 1e-12)) * scale_k


