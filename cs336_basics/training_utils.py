import numpy as np
import numpy.typing as npt
import torch

def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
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
    return (x, y)
 