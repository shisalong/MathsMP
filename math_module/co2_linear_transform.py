"""
Math CO2 — Linear Transformations: Feature Space Transformation
Applies a linear transformation matrix T to TF-IDF feature vectors.

A linear transformation T: Rⁿ → Rᵐ satisfies:
  T(u + v) = T(u) + T(v)   (additivity)
  T(cu) = cT(u)             (homogeneity)

Applied as: v' = Tv
T is constructed as a random orthogonal matrix via QR decomposition,
preserving vector norms while rotating the feature space.
"""

from dataclasses import dataclass

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class LinearTransformResult:
    original_vectors: np.ndarray  # shape (N, d) — original feature matrix
    transformed_vectors: np.ndarray  # shape (N, d) — after transformation
    transform_matrix: np.ndarray  # shape (d, d) — the T matrix
    input_dim: int
    output_dim: int
    labels: np.ndarray | None = None


def build_orthogonal_transform(dim: int, seed: int = 42) -> np.ndarray:
    """
    Build a random orthogonal transformation matrix via QR decomposition.
    QR decomposition: A = QR where Q is orthogonal (QᵀQ = I).
    This preserves vector norms: ||Tv|| = ||v||
    """
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, dim))
    Q, _ = np.linalg.qr(A)
    return Q.astype(np.float32)


def build_projection_transform(input_dim: int, output_dim: int, seed: int = 42) -> np.ndarray:
    """
    Build a random projection matrix T: Rⁿ → Rᵐ (n > m).
    Used when we want to reduce dimensions while preserving structure.
    Normalized so columns are unit vectors.
    """
    rng = np.random.default_rng(seed)
    T = rng.standard_normal((output_dim, input_dim)).astype(np.float32)
    # Normalize each row to unit length
    norms = np.linalg.norm(T, axis=1, keepdims=True)
    T = T / (norms + 1e-8)
    return T


def apply_transform(
    feature_matrix: np.ndarray,
    transform_matrix: np.ndarray | None = None,
    output_dim: int = 100,
    labels: np.ndarray | None = None,
) -> LinearTransformResult:
    """
    Apply linear transformation to feature matrix.

    Parameters:
        feature_matrix: (N, d) TF-IDF feature matrix
        transform_matrix: optional custom T matrix; if None, builds projection
        output_dim: target dimension if building projection transform
        labels: optional class labels for visualization
    """
    _n, d = feature_matrix.shape

    if transform_matrix is None:
        T = build_projection_transform(d, min(output_dim, d))
    else:
        T = transform_matrix

    # Apply: v' = Tv  (matrix multiply)
    transformed = (T @ feature_matrix.T).T  # (N, output_dim)

    return LinearTransformResult(
        original_vectors=feature_matrix,
        transformed_vectors=transformed,
        transform_matrix=T,
        input_dim=d,
        output_dim=transformed.shape[1],
        labels=labels,
    )


def plot_transform_result(result: LinearTransformResult) -> matplotlib.figure.Figure:
    """
    Visualize the effect of linear transformation on feature space.
    Shows 2D projections before and after transformation.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle("CO2: Linear Transformation — Feature Space", color="#0d9488", fontsize=13)

    colors = None
    if result.labels is not None:
        colors = ["#dc2626" if lbl == 1 else "#2563eb" for lbl in result.labels]

    for ax in axes:
        ax.set_facecolor("#f8f9fa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#e5e7eb")
        ax.tick_params(colors="#6b7280")

    # Before: first 2 dims of original
    orig_2d = result.original_vectors[:, :2]
    axes[0].scatter(orig_2d[:, 0], orig_2d[:, 1], c=colors, alpha=0.6, s=15)
    axes[0].set_title("Before Transform (TF-IDF space)", color="#0d9488")
    axes[0].set_xlabel("Feature 1", color="#6b7280")
    axes[0].set_ylabel("Feature 2", color="#6b7280")

    # After: first 2 dims of transformed
    trans_2d = result.transformed_vectors[:, :2]
    axes[1].scatter(trans_2d[:, 0], trans_2d[:, 1], c=colors, alpha=0.6, s=15)
    axes[1].set_title(
        f"After Transform T: R^{result.input_dim} → R^{result.output_dim}", color="#0d9488"
    )
    axes[1].set_xlabel("Transformed Feature 1", color="#6b7280")
    axes[1].set_ylabel("Transformed Feature 2", color="#6b7280")

    if result.labels is not None:
        from matplotlib.patches import Patch

        legend = [Patch(color="#dc2626", label="Spam"), Patch(color="#2563eb", label="Ham")]
        axes[1].legend(handles=legend, facecolor="#f8f9fa", labelcolor="#6b7280")

    plt.tight_layout()
    return fig


def run(feature_matrix: np.ndarray, labels: np.ndarray | None = None) -> LinearTransformResult:
    """Entry point for dashboard and pipeline."""
    return apply_transform(feature_matrix, output_dim=100, labels=labels)
