import os
import typing

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.LongTensor, torch.LongTensor]:
    N = dataset.shape[0]
    T = context_length
    B = batch_size
    rng = np.random.default_rng()
    st_indexes = rng.integers(
        0, N - T, (B, 1)    #size as (B, 1) for broadcast convenience
    )
    arange = np.arange(T + 1)
    indexes = st_indexes + arange       # broadcast to (B, T+1)
    sampled = dataset[indexes]
    sampled = torch.from_numpy(sampled).to(dtype=torch.long, device=device)
    x = sampled[:, :T]
    y = sampled[:, 1:]
    return (x, y) # type: ignore
 
def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
):
    checkpoint = {}
    checkpoint["model"] = model.state_dict()
    checkpoint["optimizer"] = optimizer.state_dict()
    checkpoint["iteration"] = iteration
    torch.save(checkpoint, out)

def load_checkpoint(
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    model: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    checkpoint = torch.load(src)
    if model is not None:
        model.load_state_dict(checkpoint["model"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]