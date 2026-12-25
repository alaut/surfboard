import pytest
import pyvista as pv
import torch

pv.OFF_SCREEN = True


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip tests marked gpu when CUDA is absent."""
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="needs CUDA")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
