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