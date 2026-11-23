"""Imbalance-aware training losses (Tier 1).

Motivation, from the HAM10000 runs: a client whose Dirichlet shard is ~95% one
class collapses its head to a constant predictor — u3final's head reached
malignant sensitivity 0.068 while the test set is 19.8% malignant, and fedmd hit
sensitivity 0.000 on every seed while topping the accuracy column. Plain CE on a
skewed local shard is the direct cause: it is minimised by predicting the local
majority.

Balanced Softmax (Ren et al., NeurIPS 2020) trains on prior-adjusted logits,

    L = CE(logits + log(pi_local), y),

so the head learns the prior-FREE posterior; inference then uses raw logits. In
federated non-IID this is the natural fix because `pi_local` is exactly what the
Dirichlet partition skews, and each client can compute it from its own shard
without any communication.

Applied to EVERY method, so the comparison stays a fair fight — this raises the
whole field rather than favouring one method.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def local_log_prior(labels: np.ndarray, num_classes: int,
                    device: torch.device) -> torch.Tensor:
    """log of the client's local class prior, (C,).

    Classes absent from the shard get a large negative value (~-18), which
    removes them from the local softmax: the head cannot learn a class it never
    observes, and the prototype channel is what covers those. A finite floor is
    used rather than -inf to keep the loss numerically safe.
    """
    counts = np.bincount(np.asarray(labels).astype(int), minlength=num_classes)
    prior = counts / max(counts.sum(), 1)
    t = torch.as_tensor(prior, dtype=torch.float32, device=device)
    return torch.log(t.clamp(min=1e-8))


def balanced_ce(logits: torch.Tensor, y: torch.Tensor,
                log_prior: torch.Tensor) -> torch.Tensor:
    """Balanced Softmax cross-entropy. `log_prior` is (C,), broadcast over the
    batch. Inference must use the RAW logits (no adjustment) — that is what makes
    the head prior-free."""
    return F.cross_entropy(logits + log_prior.unsqueeze(0), y)


def fuse_probs(p_head: np.ndarray, p_proto: np.ndarray) -> np.ndarray:
    """Head + prototype-inference fusion (Tier 1), parameter-free.

    The two channels fail in opposite directions: the head is accurate but
    majority-biased (high accuracy, low minority recall), prototype-distance
    inference is balanced but blunter (lower accuracy, much higher recall). An
    equal-weight average of the two probability vectors keeps both signals. It
    is deliberately parameter-free so nothing is tuned on the test set.
    """
    return 0.5 * (p_head + p_proto)
