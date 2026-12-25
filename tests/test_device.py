from functools import partial

import numpy as np
import pytest
import torch

from surfboard import device
from surfboard.board import Board, level
from surfboard.device import distance, evaluate
from surfboard.infill import Infill, composite
from surfboard.templates import shorty

R = 0.3
SPHERE = Board(length=2 * R, width=2 * R, height=2 * R)  # F = r^2/R^2 - 1


def points(n: int, seed: int = 0) -> np.ndarray:
    """n points in the box |x|, |y|, |z| < 2R."""
    return np.random.default_rng(seed).uniform(-2 * R, 2 * R, (n, 3))


def test_distance_sphere():
    """(9) of the sphere: (r^2 - R^2)/2r, or -(R + z) where the tail plane wins [13]."""
    p = points(1000)
    r, z = np.linalg.norm(p, axis=1), p[:, 2]
    sphere, plane = r**2 / R**2 - 1, -(R + z) / R
    expected = np.where(sphere > plane, (r**2 - R**2) / (2 * r), -(R + z))
    measured = evaluate(partial(distance, partial(level, SPHERE)), p, "cpu")
    np.testing.assert_allclose(measured, expected, rtol=1e-12, atol=1e-15)


def test_chunks(monkeypatch):
    """Chunked evaluation reproduces a single pass bit for bit."""
    p = points(1000)
    fn = partial(composite, shorty.board, Infill(kind="gyroid"))
    whole = evaluate(fn, p, "cpu")
    monkeypatch.setattr(device, "CPU_CHUNK", 37)
    np.testing.assert_array_equal(evaluate(fn, p, "cpu"), whole)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["spines", "gyroid"])
def test_cuda(kind):
    """The float64 composite on CUDA matches CPU to rounding."""
    p = points(100_000)
    fn = partial(composite, shorty.board, Infill(kind=kind))
    cuda, cpu = evaluate(fn, p, "cuda"), evaluate(fn, p, "cpu")
    np.testing.assert_allclose(cuda, cpu, rtol=1e-12, atol=1e-15)


def test_select_device():
    """An explicit device wins; the default follows CUDA availability."""
    assert device.select_device("cpu") == torch.device("cpu")
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert device.select_device().type == expected
