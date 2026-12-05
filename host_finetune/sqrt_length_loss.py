"""Tempered per-example loss for one gradient-accumulation window.

The completed multitask run used token-mean loss. This module is the
square-root alternative, alpha = 0.5:

    L = sum_i (T_i**alpha * mean_i) / sum_i (T_i**alpha)

mean_i is the mean cross-entropy of example i. Every supervised token stays
in that mean. Alpha changes the example's multiplier, not which tokens exist.

Hugging Face passes one num_items_in_batch into every microbatch of the
window and, when that value is present and the model accepts loss kwargs,
does not divide by the accumulation step count. One shared divisor cannot
implement alpha = 0.5 for unequal lengths. The trainer must keep passing a
non-empty item count so the extra division stays off, while compute_loss
divides each microbatch by sqrt(T_i) * sum_j sqrt(T_j).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch


ALPHA = 0.5


def example_weight(supervised_tokens: int, alpha: float = ALPHA) -> float:
    """T_i**alpha. T_i is the shifted supervised-token count."""
    if supervised_tokens < 1:
        raise ValueError(f"supervised token count must be positive, got {supervised_tokens}")
    if alpha < 0:
        raise ValueError(f"alpha must be non-negative, got {alpha}")
    return float(supervised_tokens) ** float(alpha)


def window_denominator(counts: Sequence[int], alpha: float = ALPHA) -> float:
    if not counts:
        raise ValueError("an accumulation window needs at least one example")
    return sum(example_weight(count, alpha) for count in counts)


def shifted_supervised_count(labels: torch.Tensor, ignore_index: int = -100) -> int:
    """Match ForCausalLMLoss's default shift: position t predicts token t+1."""
    if labels.ndim == 1:
        labels = labels.unsqueeze(0)
    if labels.ndim != 2 or labels.shape[1] < 2:
        raise ValueError(f"labels must be [batch, seq>=2], got {tuple(labels.shape)}")
    return int((labels[:, 1:] != ignore_index).sum().item())


def microbatch_loss(
    token_loss_sum: torch.Tensor,
    supervised_tokens: int,
    denominator: float,
    alpha: float = ALPHA,
) -> torch.Tensor:
    """Scalar to backward for one microbatch.

    token_loss_sum is the sum of per-token cross-entropies, not their mean.
    denominator is sum_j T_j**alpha for this window and does not depend on
    the parameter. Summing these scalars across the window equals L.
    """
    if denominator <= 0:
        raise ValueError(f"window denominator must be positive, got {denominator}")
    weight = example_weight(supervised_tokens, alpha)
    return (weight * (token_loss_sum / supervised_tokens)) / denominator


def reference_loss(
    token_loss_sums: Sequence[torch.Tensor],
    counts: Sequence[int],
    alpha: float = ALPHA,
) -> torch.Tensor:
    if len(token_loss_sums) != len(counts):
        raise ValueError("one token-loss sum is required per example")
    denominator = window_denominator(counts, alpha)
    total = None
    for token_sum, count in zip(token_loss_sums, counts):
        term = microbatch_loss(token_sum, count, denominator, alpha)
        total = term if total is None else total + term
    if total is None:
        raise ValueError("empty window")
    return total


def accumulation_divisor_applied(
    *,
    num_items_in_batch_supplied: bool,
    model_accepts_loss_kwargs: bool,
    compute_loss_func_installed: bool = False,
) -> bool:
    """True when Trainer.training_step will divide the scalar by the step count.

    The installed transformers 5.5 condition is copied here so the CPU test
    locks the branch the GPU worker has to keep closed.
    """
    return (not model_accepts_loss_kwargs or not num_items_in_batch_supplied) and not compute_loss_func_installed


def loss_shares(rows: Sequence[dict], alpha: float = ALPHA) -> dict[str, float]:
    """Weight shares of a materialized visit plan. Does not change the rows."""
    totals: dict[str, float] = {}
    for row in rows:
        key = row["source"] if row["task"] == "complete_short" else row["task"]
        totals[key] = totals.get(key, 0.0) + example_weight(int(row["supervised_tokens"]), alpha)
    denominator = sum(totals.values())
    return {key: value / denominator for key, value in totals.items()}
