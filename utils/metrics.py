import math
from typing import List

import torch
import torch.nn.functional as F


def token_nll_from_logits(logits: torch.Tensor, target_token: torch.Tensor) -> float:
    """
    logits: [batch, seq, vocab]
    target_token: [batch] or [1]
    Returns scalar negative log likelihood for the last-token prediction.
    """
    log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
    nll = -log_probs.gather(dim=-1, index=target_token.view(-1, 1)).squeeze().item()
    return float(nll)


def perplexity_from_nlls(nlls: List[float]) -> float:
    if not nlls:
        return float("inf")
    return math.exp(sum(nlls) / len(nlls))


def running_perplexity(total_nll: float, total_steps: int) -> float:
    if total_steps <= 0:
        return float("inf")
    return math.exp(total_nll / total_steps)