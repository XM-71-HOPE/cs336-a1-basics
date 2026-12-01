import math
import einops
import torch
from torch import nn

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