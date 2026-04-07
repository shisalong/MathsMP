"""
Shared pytest fixtures for all test modules.
"""

import matplotlib

matplotlib.use("Agg")  # non-interactive backend — no display needed in tests

import numpy as np
import pytest


@pytest.fixture
def small_feature_matrix():
    """50 samples x 100 features, float32."""
    rng = np.random.default_rng(0)
    return rng.standard_normal((50, 100)).astype(np.float32)


@pytest.fixture
def binary_labels():
    """50 binary labels, ~50/50 split."""
    rng = np.random.default_rng(0)
    return (rng.random(50) > 0.5).astype(int)


@pytest.fixture
def train_test_split(small_feature_matrix, binary_labels):
    """Returns (X_train, y_train, X_test, y_test) with 80/20 split."""
    X, y = small_feature_matrix, binary_labels
    split = 40
    return X[:split], y[:split], X[split:], y[split:]
