import math

import einops
import torch
from torch import nn

class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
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

class Embedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        weight_tensor = torch.zeros(
            (num_embeddings, embedding_dim),
            device=device,
            dtype=dtype
        )
        self.weight = nn.Parameter(weight_tensor)
        nn.init.trunc_normal_(
            self.weight,
            mean = 0,
            std = 1,
            a = -3, b = 3
        )

    def forward(
        self,
        token_ids: torch.LongTensor
    ) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        gamma_tensor = torch.ones(size = (d_model, ), device=device, dtype=dtype)
        self.g = nn.Parameter(gamma_tensor)
        self.d_model = d_model
        self.eps = eps

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt((x*x).mean(dim = -1, keepdim=True)+ self.eps)
        res = einops.einsum(
            x / rms, self.g,
            "... in, in -> ... in"
        )
        return res.to(in_dtype)

class SiLU(nn.Module):
    def __init__(
        self
    ):
        super().__init__()

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        return x * x.sigmoid()


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.W1 = Linear(
            in_features=d_model,
            out_features=d_ff,
            device=device,
            dtype = dtype
        )
        self.W2 = Linear(
            in_features=d_ff,
            out_features=d_model,
            device=device,
            dtype = dtype
        )
        self.W3 = Linear(
            in_features=d_model,
            out_features=d_ff,
            device=device,
            dtype = dtype
        )
        self.silu = SiLU()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.W2(
            self.silu(self.W1(x)) * self.W3(x)
        )

class RoPE(nn.Module):
    cos_cache: torch.Tensor
    sin_cache: torch.Tensor
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None
    ):
        super().__init__()
        thetas = 1 / theta ** torch.linspace(0 / d_k, (d_k - 2) / d_k, d_k // 2, device=device, dtype = torch.float32)
        angles = einops.einsum(
            thetas, torch.arange(max_seq_len, device=device, dtype=torch.float32), 
            "d_k_over_2, msl -> msl d_k_over_2"
        )
        self.register_buffer("cos_cache", angles.cos(), persistent=False)
        self.register_buffer("sin_cache", angles.sin(), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor
    ) -> torch.Tensor:
        a = x[..., ::2]
        b = x[..., 1::2]
        cos = self.cos_cache[token_positions]
        sin = self.sin_cache[token_positions]

        a_rot = a*cos - b*sin
        b_rot = a*sin + b*cos

        return einops.rearrange(
            [a_rot, b_rot], "coord ... pair -> ... (pair coord)"
        )

class Softmax(nn.Module):
    def __init__(
        self
    ):
        super().__init__()

    def forward(
        self,
        x: torch.Tensor,
        dim: int
    ) -> torch.Tensor:
        tmp = x.amax(dim = dim, keepdim=True)
        tmp = x - tmp
        return tmp.exp()/tmp.exp().sum(dim = dim, keepdim=True)

