import math

import einops
import torch
from torch import nn

class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device = None,
        dtype = None,
    ):
        super().__init__()
        weight_tensor = torch.zeros(
            (out_features, in_features),
            device=device,
            dtype=dtype
        )
        self.weight = nn.Parameter(weight_tensor)
        std = math.sqrt(2/(in_features+out_features))
        nn.init.trunc_normal_(
            self.weight,
            mean = 0,
            std = std,
            a = -3*std,
            b = 3*std
        )

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        return einops.einsum(
            self.weight, x,
            "out in, ... in -> ... out"
        )