"""Time the built-board level (7) with (9) per device; python benchmarks/field.py."""

import time
from functools import partial

import numpy as np
import torch

from surfboard.device import evaluate
from surfboard.infill import Infill, composite
from surfboard.templates import shorty


def seconds(fn, points: np.ndarray, device: str, repeat: int = 3) -> float:
    """Best wall time of evaluate over repeat runs after one warm-up."""
    evaluate(fn, points[:1000], device)
    best = np.inf
    for _ in range(repeat):
        start = time.perf_counter()
        evaluate(fn, points, device)
        if device == "cuda":
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


def main() -> None:
    devices = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
    rng = np.random.default_rng(0)
    print("| kind | points | " + " | ".join(devices) + " |")
    print("| --- | --- | " + " | ".join("---" for _ in devices) + " |")
    for kind in ("spines", "gyroid"):
        fn = partial(composite, shorty.board, Infill(kind=kind))
        for n in (2**18, 2**22):
            p = rng.uniform(-1, 1, (n, 3)) * [0.3, 0.1, 0.95]
            times = [f"{seconds(fn, p, d):.3f} s" for d in devices]
            print(f"| {kind} | {n} | " + " | ".join(times) + " |")


if __name__ == "__main__":
    main()
