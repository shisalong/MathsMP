"""
Math CO3 — Orthonormal Bases & Inner Products: PCA Dimensionality Reduction
Reduces 10,000-dim TF-IDF feature vectors to 50 principal components.

Steps:
1. Center data: X̄ = X - μ
2. Covariance matrix: C = (1/N) X̄ᵀX̄
3. Eigendecomposition: C = VΛVᵀ  (V = eigenvectors, Λ = eigenvalues)
4. Select top-K eigenvectors (principal components)
5. Project: Z = X̄V_K  (orthonormal basis projection)

Inner product connection: principal components are orthonormal basis vectors
where ⟨vᵢ, vⱼ⟩ = δᵢⱼ (Kronecker delta — orthonormality condition)
"""

from dataclasses import dataclass

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

from config.settings import PCA_N_COMPONENTS


@dataclass
class PCAResult:
    original_matrix: np.ndarray  # (N, d) — input
    reduced_matrix: np.ndarray  # (N, k) — output
    components: np.ndarray  # (k, d) — principal component vectors
    eigenvalues: np.ndarray  # (d,) — all eigenvalues
    explained_variance_ratio: np.ndarray  # (k,) — variance explained per PC
    cumulative_variance: np.ndarray  # (k,) — cumulative explained variance
    mean: np.ndarray  # (d,) — feature mean (for centering)
    n_components: int
    labels: np.ndarray | None = None


def compute_pca(
    feature_matrix: np.ndarray,
    n_components: int = PCA_N_COMPONENTS,
    labels: np.ndarray | None = None,
) -> PCAResult:
    """
    Compute PCA from scratch using eigendecomposition.
    Shows the full mathematical derivation steps.
    """
    N, d = feature_matrix.shape
    k = min(n_components, d, N)

    # Step 1: Center the data
    mean = feature_matrix.mean(axis=0)
    X_centered = feature_matrix - mean

    # Step 2: Covariance matrix C = (1/N) XᵀX
    # Use SVD-based approach for numerical stability with high-dim data
    # C = (1/N) X̄ᵀX̄  →  eigenvalues of C = singular values² / N
    if d > N:
        # Gram matrix trick: eigenvalues of X̄X̄ᵀ = eigenvalues of X̄ᵀX̄ (non-zero)
        gram = (X_centered @ X_centered.T) / N
        eigenvalues_gram, eigenvectors_gram = np.linalg.eigh(gram)
        # Sort descending
        idx = np.argsort(eigenvalues_gram)[::-1]
        eigenvalues_gram = eigenvalues_gram[idx]
        eigenvectors_gram = eigenvectors_gram[:, idx]
        # Recover principal components from gram eigenvectors
        eigenvalues = eigenvalues_gram[:k]
        components = (X_centered.T @ eigenvectors_gram[:, :k]) / (
            np.sqrt(np.maximum(eigenvalues_gram[:k], 1e-10)) * np.sqrt(N)
        )
        components = components.T  # (k, d)
    else:
        # Standard covariance eigendecomposition
        cov = (X_centered.T @ X_centered) / N
        eigenvalues_all, eigenvectors_all = np.linalg.eigh(cov)
        idx = np.argsort(eigenvalues_all)[::-1]
        eigenvalues_all = eigenvalues_all[idx]
        eigenvectors_all = eigenvectors_all[:, idx]
        eigenvalues = eigenvalues_all[:k]
        components = eigenvectors_all[:, :k].T  # (k, d)

    # Step 3: Explained variance ratio
    total_variance = float(np.sum(np.maximum(eigenvalues, 0)))
    explained = np.maximum(eigenvalues, 0) / (total_variance + 1e-10)
    cumulative = np.cumsum(explained)

    # Step 4: Project data onto principal components
    # Z = X̄ · Vₖᵀ  (inner product with each principal component)
    reduced = X_centered @ components.T  # (N, k)

    return PCAResult(
        original_matrix=feature_matrix,
        reduced_matrix=reduced,
        components=components,
        eigenvalues=eigenvalues,
        explained_variance_ratio=explained,
        cumulative_variance=cumulative,
        mean=mean,
        n_components=k,
        labels=labels,
    )


def plot_pca_result(result: PCAResult) -> matplotlib.figure.Figure:
    """3-panel plot: explained variance, 2D projection, 3D projection."""
    fig = plt.figure(figsize=(16, 5))
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle("CO3: PCA — Dimensionality Reduction", color="#0d9488", fontsize=13)

    colors = None
    if result.labels is not None:
        colors = ["#dc2626" if lbl == 1 else "#2563eb" for lbl in result.labels]

    # Panel 1: Explained variance curve
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.set_facecolor("#f8f9fa")
    k = min(50, len(result.explained_variance_ratio))
    ax1.bar(range(k), result.explained_variance_ratio[:k], color="#7c3aed", alpha=0.7)
    ax1.plot(result.cumulative_variance[:k], color="#0d9488", linewidth=2, label="Cumulative")
    ax1.axhline(0.95, color="#dc2626", linestyle="--", alpha=0.7, label="95% threshold")
    ax1.set_title("Explained Variance", color="#0d9488")
    ax1.set_xlabel("Principal Component", color="#6b7280")
    ax1.set_ylabel("Variance Ratio", color="#6b7280")
    ax1.tick_params(colors="#6b7280")
    ax1.legend(facecolor="#f8f9fa", labelcolor="#6b7280", fontsize=8)
    for spine in ax1.spines.values():
        spine.set_edgecolor("#e5e7eb")

    # Panel 2: 2D projection (PC1 vs PC2)
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.set_facecolor("#f8f9fa")
    ax2.scatter(result.reduced_matrix[:, 0], result.reduced_matrix[:, 1], c=colors, alpha=0.5, s=10)
    ax2.set_title("2D Projection (PC1 vs PC2)", color="#0d9488")
    ax2.set_xlabel("PC1", color="#6b7280")
    ax2.set_ylabel("PC2", color="#6b7280")
    ax2.tick_params(colors="#6b7280")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#e5e7eb")

    # Panel 3: 3D projection (PC1, PC2, PC3)
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    ax3.set_facecolor("#f8f9fa")
    if result.reduced_matrix.shape[1] >= 3:
        ax3.scatter(
            result.reduced_matrix[:, 0],
            result.reduced_matrix[:, 1],
            result.reduced_matrix[:, 2],
            c=colors,
            alpha=0.4,
            s=8,
        )
    ax3.set_title("3D Projection (PC1-PC3)", color="#0d9488")
    ax3.set_xlabel("PC1", color="#6b7280", fontsize=8)
    ax3.set_ylabel("PC2", color="#6b7280", fontsize=8)
    ax3.set_zlabel("PC3", color="#6b7280", fontsize=8)
    ax3.tick_params(colors="#6b7280", labelsize=7)

    plt.tight_layout()
    return fig


def run(
    feature_matrix: np.ndarray,
    n_components: int = PCA_N_COMPONENTS,
    labels: np.ndarray | None = None,
) -> PCAResult:
    """Entry point for dashboard and pipeline."""
    return compute_pca(feature_matrix, n_components=n_components, labels=labels)
