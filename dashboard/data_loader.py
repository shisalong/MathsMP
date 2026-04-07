"""
Data Loader — loads dataset or generates demo data for the math pipeline.
Keeps all data concerns out of the page files.
"""

import numpy as np
import streamlit as st


def load_demo_data(
    n_samples: int, n_features: int = 500, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic feature matrix and labels for demo mode."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_features)).astype(np.float32)
    y = (rng.random(n_samples) > 0.4).astype(int)
    X[y == 1] += rng.standard_normal((y.sum(), n_features)).astype(np.float32) * 0.5
    return X, y


def load_real_data(n_samples: int, n_features: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Load and vectorize the active dataset. Returns (X, y) or raises on failure."""
    from datasets.downloader import load_dataset
    from pipeline.feature_extractor import FeatureExtractor

    df = load_dataset()
    if df.empty:
        raise FileNotFoundError("Dataset not found. Run: uv run python -m datasets.downloader")
    df = df.sample(min(n_samples, len(df)), random_state=42)
    fe = FeatureExtractor(max_features=n_features)
    X = fe.fit_transform(df["text"].tolist())
    y = df["label"].values
    return X.astype(np.float32), y.astype(int)


def get_dataset_size() -> int:
    """Return total rows in the active dataset, or 0 if not downloaded."""
    from config.settings import ACTIVE_DATASET, PROCESSED_DIR

    path = PROCESSED_DIR / f"{ACTIVE_DATASET}.parquet"
    if not path.exists():
        return 0
    import pandas as pd

    return len(pd.read_parquet(path, columns=["label"]))


def get_data(use_demo: bool, n_samples: int) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Entry point for pages — returns (X, y) or None on error.
    Handles error display inside streamlit.
    """
    if use_demo:
        return load_demo_data(n_samples)
    try:
        return load_real_data(n_samples)
    except FileNotFoundError as e:
        st.error(str(e))
        return None
