from collections.abc import Callable
import math
from typing import Any, Callable, Iterable

import einops
import torch
from .functions import *
from torch import nn, optim

class SGD(optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
    ): 
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1

        return loss

class AdamW(optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 1e-4,
        eps: float = 1e-5
    ):
        b1, b2 = betas
        defaults = {
            "lr": lr,
            "b1": b1,
            "b2": b2,
            "weight_decay": weight_decay,
            "eps": eps
        }
        super().__init__(params, defaults)

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            b1 = group["b1"]
            b2 = group["b2"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                t = state.get("t", 1)
                a_t = lr * math.sqrt(1 - b2 ** t) / (1 - b1 ** t)
                p.data -= lr*weight_decay*p.data
                m = state.get("m", 0)
                m = b1 * m + (1 - b1)*p.grad
                v = state.get("v", 0)
                v = b2 * v + (1 - b2)*(p.grad*p.grad)
                p.data -= a_t*m/(torch.sqrt(v) + eps)
                state["m"] = m
                state["v"] = v
                state["t"] = t + 1
        return loss

def cosine_lr_schedule(
    t: int,
    lr_max: float,
    lr_min: float,
    T_w: int,
    T_c: int,
) -> float:
    if t < T_w:
        return t / T_w * lr_max
    if t > T_c:
        return lr_min
    return lr_min + 0.5 * (1 + math.cos((t - T_w) * math.pi / (T_c - T_w))) * (
        lr_max - lr_min
    )

def gradient_clipping(
    params: Iterable[nn.Parameter],
    max_l2_norm: float,
    eps: float = 1e-6
):
    l2_norms = []
    for p in params:
        if p.grad is None:
            continue
        l2_norms.append(
            torch.linalg.vector_norm(p.grad)
        )
    l2_norm = torch.linalg.vector_norm(torch.stack(l2_norms))
    if l2_norm < max_l2_norm: 
        return
    for p in params:
        if p.grad is None:
            continue
        p.grad *= max_l2_norm / (l2_norm + eps)