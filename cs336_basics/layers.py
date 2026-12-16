import math
from typing import Any

import einops
import torch
from .functions import *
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
            "out_dim in_dim, ... in_dim -> ... out_dim"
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
        eps: float | None = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if eps is None:
            eps = 1e-5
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
            "... d_model, d_model -> ... d_model"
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
        return silu(x)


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
        token_positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        a = x[..., ::2]
        b = x[..., 1::2]

        if token_positions is not None:
            cos = self.cos_cache[token_positions]
            sin = self.sin_cache[token_positions]
        else:
            seq_len = x.shape[-2]
            cos = self.cos_cache[0:seq_len]
            sin = self.sin_cache[0:seq_len]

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
        return softmax(x, dim)

class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RoPE | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()
        self.Wq = Linear(
            d_model,
            d_model,
            device,
            dtype
        )
        self.Wk = Linear(
            d_model,
            d_model,
            device,
            dtype
        )
        self.Wv = Linear(
            d_model,
            d_model,
            device,
            dtype
        )
        self.Wo = Linear(
            d_model,
            d_model,
            device,
            dtype
        )
        self.rope = rope

        self.num_heads = num_heads

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        token_positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        Q_splits = einops.rearrange(
            Q,
            "... seq_len (num_heads d_head) -> ... num_heads seq_len d_head",
            num_heads = self.num_heads
        )
        K_splits = einops.rearrange(
            K,
            "... seq_len (num_heads d_head) -> ... num_heads seq_len d_head",
            num_heads = self.num_heads
        )
        V_splits = einops.rearrange(
            V,
            "... seq_len (num_heads d_head) -> ... num_heads seq_len d_head",
            num_heads = self.num_heads
        )

        if self.rope is not None:
            Q_splits = self.rope(
                Q_splits,
                token_positions
            )
            K_splits = self.rope(
                K_splits,
                token_positions
            )
        
        res = einops.rearrange(
            scaled_dot_product_attention(
                Q_splits, K_splits, V_splits,
                mask
            ),
            "... num_heads seq_len d_head -> ... seq_len (num_heads d_head)",
        )

        return self.Wo(res)

class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope: RoPE | None = None,
        rms_norm_eps: float | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()
        if rms_norm_eps is None:
            self.n1 = RMSNorm(
                d_model = d_model,
                device = device,
                dtype = dtype
            )
            self.n2 = RMSNorm(
                d_model = d_model,
                device = device,
                dtype = dtype
            )
        else:
            self.n1 = RMSNorm(
                d_model = d_model,
                eps = rms_norm_eps,
                device = device,
                dtype = dtype
            )
            self.n2 = RMSNorm(
                d_model = d_model,
                eps = rms_norm_eps,
                device = device,
                dtype = dtype
            ) 
        self.mhsa = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            rope=rope,
            device=device,
            dtype=dtype
        )
        self.ffn = SwiGLU(
            d_model=d_model,
            d_ff = d_ff,
            device=device,
            dtype=dtype
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        token_positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        y = x + self.mhsa(
            self.n1(x),
            mask,
            token_positions,
        )
        return y + self.ffn(self.n2(y))
    
class TransformerLM(nn.Sequential):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        d_ff: int,
        num_heads: int,
        rope_theta: float,
        rms_norm_eps: float | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.embedding = Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            device=device,
            dtype=dtype
        )

        self.rope = RoPE(
            theta=rope_theta,
            d_k = d_model // num_heads,
            max_seq_len=context_length,
            device = device,
        )

        self.num_layers = num_layers

        self.mask = torch.ones(
            size = (context_length, context_length),
            device=device,
            dtype=torch.bool,
        ).tril_(0)

        self.transformers = nn.ModuleList(
            TransformerBlock(
                d_model=d_model,
                d_ff=d_ff,
                num_heads=num_heads,
                rope = self.rope,
                rms_norm_eps=rms_norm_eps,
                device=device,
                dtype=dtype,
            ) for _ in range(0, num_layers)
        )

        self.final_norm = RMSNorm(
            d_model=d_model,
            eps=rms_norm_eps,
            device=device,
            dtype=dtype
        )

        self.lm_head = Linear(
            in_features=d_model,
            out_features=vocab_size,
            device=device,
            dtype=dtype
        )

    def forward(
        self,
        in_tokens: torch.LongTensor,
    ) -> torch.Tensor:
        seq_len = in_tokens.shape[-1]
        y = self.embedding(
            in_tokens
        )
        for i in range(0, self.num_layers):
            y = self.transformers[i](
                y,
                self.mask[0:seq_len, 0:seq_len]
            )
        y = self.final_norm(y)
        y = self.lm_head(y)
        return y

    def decode(
        self,
        prefill_tokens: torch.LongTensor,
        max_tokens: int,
        temperature: float,
        top_p: float,
        eot_token_id: int = 256
    ) -> tuple[list[int], int]:
        # if not 0 < temperature <= 1:
            # raise ValueError(f"Illegal temperature: {temperature}")
        if not 0 <= top_p <= 1:
            raise ValueError(f"Illegal top_p: {top_p}")
        prompt_len = prefill_tokens.shape[-1]
        res = []
        with torch.no_grad():
            token_cnt = 0
            while(token_cnt < max_tokens):
                # temperatured softmax
                logits = self(prefill_tokens)[..., -1, :]       # keep the last token
                probs = softmax(logits / temperature, dim = -1)

                # top-p
                sorted_probs, idx = torch.sort(probs, dim = -1, descending=True)
                sum_probs = sorted_probs.cumsum(dim=-1)
                k = (sum_probs < top_p).sum(dim=-1, keepdim=True) + 1   # sum_probs < top_p: BoolTensor, summing over it for k, plus such that sum >= top_p
                positions = torch.arange(0, probs.shape[-1], device=probs.device)
                keep = positions < k
                qrobs = sorted_probs.masked_fill(~keep, 0) # qrobs = q + probs, as handout shows

                # sampling
                new_token_idx = torch.multinomial(
                    qrobs, num_samples=1
                )
                new_token = idx[new_token_idx]
                token_cnt+=1

                # eot
                if new_token.item() == eot_token_id:
                    break

                # new prefill tokens
                prefill_tokens = torch.cat((prefill_tokens, new_token)) # type: ignore

            res = prefill_tokens[prompt_len:].tolist()

        return res, token_cnt