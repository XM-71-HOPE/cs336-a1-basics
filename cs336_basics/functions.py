import math
import einops
import torch
from torch import nn, Tensor
from jaxtyping import Bool, Float, Int

def silu(
    x: torch.Tensor
) -> torch.Tensor:
    return x*x.sigmoid()

def softmax(
    x: torch.Tensor,
    dim: int
) -> torch.Tensor:
    tmp = x.amax(dim = dim, keepdim=True)
    tmp = x - tmp
    return tmp.exp()/tmp.exp().sum(dim = dim, keepdim=True)

def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> torch.Tensor:
    d_k = Q.shape[-1]
    QK_T = einops.einsum(
        Q, K,
        "... queries d_k, ... keys d_k -> ... queries keys",
    ) / math.sqrt(d_k)
    if mask is not None:
        QK_T.masked_fill_(~mask, -torch.inf)
    return softmax(QK_T, -1) @ V

def cross_entropy_loss(
    logits: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"], 
    return_perplexity: bool = False
):

    tmp = logits - logits.amax(dim = -1, keepdim=True)
    log_sum_exp = torch.log(tmp.exp().sum(dim = -1))
    target_logits = tmp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    if not return_perplexity:
        return (log_sum_exp - target_logits).mean()

    return torch.exp((log_sum_exp - target_logits).mean())

def apply_top_p(
    probs: Float[Tensor, " batch_size vocab_size"], top_p: float
) -> torch.Tensor:
    sorted_probs, idx = torch.sort(probs, dim = -1, descending=True)
    sum_probs = sorted_probs.cumsum(dim=-1)
    k = (sum_probs < top_p).sum(dim=-1) + 1   # sum_probs < top_p: BoolTensor, summing over it for k, plus such that sum >= top_p
    positions = torch.arange(0, probs.shape[-1], device=probs.device)
    keep = positions < k[:, None]
    qrobs = sorted_probs.masked_fill(~keep, 0) # qrobs = q + probs, as handout shows
    return qrobs