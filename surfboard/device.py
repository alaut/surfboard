"""Device choice, chunked evaluation and distance scaling (9) in docs/model.md."""

from collections.abc import Callable

import numpy as np
import torch
from numpy.typing import NDArray

# Peak CUDA bytes per point of (7) with (9): 260 measured, 4x margin
POINT_BYTES = 1024
CPU_CHUNK = 2**20


def select_device(device: torch.device | str | None = None) -> torch.device:
    """The given device; otherwise CUDA when present, else CPU."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def adaptive_chunk_size(device: torch.device, fraction: float = 0.5) -> int:
    """Points per chunk: a fraction of free CUDA memory, a fixed count on CPU."""
    if device.type != "cuda":
        return CPU_CHUNK
    free, _ = torch.cuda.mem_get_info(device)
    return max(1, int(fraction * free / POINT_BYTES))


def evaluate(
    fn: Callable[..., torch.Tensor],
    points: NDArray,
    device: torch.device | str | None = None,
) -> NDArray:
    """fn(x, y, z) on points (N, 3) in float64 chunks on device, as NumPy."""
    dev = select_device(device)
    chunk = adaptive_chunk_size(dev)
    out = np.empty(len(points))
    for i in range(0, len(points), chunk):
        p = torch.as_tensor(points[i : i + chunk], dtype=torch.float64, device=dev)
        out[i : i + chunk] = fn(*p.T).numpy(force=True)
    return out


def distance(
    fn: Callable[..., torch.Tensor], x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Level fn scaled to distance near its zero set, F/|grad F|, (9) [13]."""
    p = torch.stack([x, y, z]).detach().requires_grad_(True)
    with torch.enable_grad():
        F = fn(*p)
        (g,) = torch.autograd.grad(F.sum(), p)
    norm = torch.linalg.vector_norm(g, dim=0).clamp_min(torch.finfo(F.dtype).tiny)
    return F.detach() / norm
