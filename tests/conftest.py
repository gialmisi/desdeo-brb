"""Shared pytest fixtures and markers for the desdeo-brb test suite."""

import numpy as np
import pytest

from desdeo_brb.jax_backend import JAX_AVAILABLE


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "requires_jax: skip when the optional JAX backend is not installed"
    )


def pytest_collection_modifyitems(config, items):
    if JAX_AVAILABLE:
        return
    skip = pytest.mark.skip(reason="JAX not installed")
    for item in items:
        if "requires_jax" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def sine_data():
    """Factory for the toy 1-D sine dataset shared by the integration tests.

    The first output is ``(sin(6x) + 1) / 2`` with ``x`` drawn uniformly on
    ``[0, 1)``. Passing ``n_outputs=2`` adds a second output on a wider scale.
    """

    def _make(seed=0, n=120, n_outputs=1):
        rng = np.random.default_rng(seed)
        X = rng.random((n, 1))
        first = (np.sin(6.0 * X[:, 0]) + 1.0) / 2.0
        if n_outputs == 1:
            return X, first
        second = 100.0 + 300.0 * X[:, 0] ** 2
        return X, np.column_stack([first, second])

    return _make
