"""
Math CO1 — Partial Differential Equations: Image Denoising
Applies the 2D heat equation (diffusion PDE) to denoise image spam attachments.

PDE: ∂u/∂t = α∇²u  (heat/diffusion equation)
Discretized: u[i,j,t+1] = u[i,j,t] + α·Δt·(∇²u)[i,j,t]
Laplacian: ∇²u ≈ u[i-1,j] + u[i+1,j] + u[i,j-1] + u[i,j+1] - 4·u[i,j]
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from config.settings import SYNTHETIC_DIR


@dataclass
class PDEResult:
    original: np.ndarray  # noisy image array (H x W x 3)
    denoised: np.ndarray  # denoised image array
    iterations: int
    alpha: float
    convergence: list[float]  # MSE between iterations (shows convergence)
    image_path: Path


def _to_float(img_array: np.ndarray) -> np.ndarray:
    return img_array.astype(np.float64) / 255.0


def _to_uint8(img_array: np.ndarray) -> np.ndarray:
    return np.clip(img_array * 255.0, 0, 255).astype(np.uint8)


def _laplacian(u: np.ndarray) -> np.ndarray:
    """Compute discrete Laplacian ∇²u using finite differences."""
    lap = np.zeros_like(u)
    lap[1:-1, 1:-1] = (
        u[:-2, 1:-1]  # u[i-1, j]
        + u[2:, 1:-1]  # u[i+1, j]
        + u[1:-1, :-2]  # u[i, j-1]
        + u[1:-1, 2:]  # u[i, j+1]
        - 4 * u[1:-1, 1:-1]
    )
    return lap


def apply_heat_equation(
    image_path: Path,
    alpha: float = 0.1,
    dt: float = 0.25,
    iterations: int = 20,
) -> PDEResult:
    """
    Apply 2D heat equation PDE to denoise a noisy image.

    Parameters:
        image_path: path to noisy image
        alpha: diffusion coefficient (higher = more smoothing)
        dt: time step (must satisfy dt <= 1/(4*alpha) for stability)
        iterations: number of PDE iterations
    """
    img = Image.open(image_path).convert("RGB")
    original = np.array(img)
    u = _to_float(original.copy())

    convergence = []

    for _ in range(iterations):
        u_prev = u.copy()
        for c in range(3):  # apply per channel (R, G, B)
            lap = _laplacian(u[:, :, c])
            u[:, :, c] = u[:, :, c] + alpha * dt * lap

        # Track convergence: mean squared change per iteration
        mse = float(np.mean((u - u_prev) ** 2))
        convergence.append(mse)

    denoised = _to_uint8(u)

    return PDEResult(
        original=original,
        denoised=denoised,
        iterations=iterations,
        alpha=alpha,
        convergence=convergence,
        image_path=image_path,
    )


def plot_pde_result(result: PDEResult) -> matplotlib.figure.Figure:
    """Generate a 3-panel plot: original | denoised | convergence curve."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.patch.set_facecolor("#ffffff")

    for ax in axes:
        ax.set_facecolor("#f8f9fa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#e5e7eb")

    axes[0].imshow(result.original)
    axes[0].set_title("Original (Noisy)", color="#0d9488", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(result.denoised)
    axes[1].set_title(
        f"Denoised (α={result.alpha}, {result.iterations} iters)", color="#0d9488", fontsize=11
    )
    axes[1].axis("off")

    axes[2].plot(result.convergence, color="#7c3aed", linewidth=2)
    axes[2].set_title("PDE Convergence (MSE per iteration)", color="#0d9488", fontsize=11)
    axes[2].set_xlabel("Iteration", color="#6b7280")
    axes[2].set_ylabel("MSE", color="#6b7280")
    axes[2].tick_params(colors="#6b7280")
    axes[2].grid(True, alpha=0.2, color="#e5e7eb")

    plt.tight_layout()
    return fig


def run(image_path: Path | None = None, iterations: int = 20) -> PDEResult:
    """
    Entry point for dashboard and pipeline.
    If no image_path given, uses the most recent synthetic image.
    """
    if image_path is None:
        images = sorted(SYNTHETIC_DIR.glob("*.png"))
        if not images:
            from simulator.email_builder import _generate_synthetic_image

            image_path = _generate_synthetic_image("WIN FREE MONEY CLICK NOW LIMITED OFFER")
        else:
            image_path = images[-1]

    return apply_heat_equation(image_path, iterations=iterations)
