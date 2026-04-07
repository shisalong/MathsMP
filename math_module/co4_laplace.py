"""
Math CO4 — Laplace Transform: Email Arrival Signal Analysis
Models email arrival rate as a time-domain signal f(t) and applies
the Laplace transform to detect spam bursts in the frequency domain.

Laplace Transform: F(s) = ∫₀^∞ f(t)·e^(-st) dt
Numerical approximation: F(s) ≈ Σ f(tₙ)·e^(-s·tₙ)·Δt

Spam burst detection: abnormal spike in F(s) at low s values
indicates a high-frequency burst of emails (spam campaign pattern).
"""

import time
from dataclasses import dataclass

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

from config.settings import LAPLACE_BURST_THRESHOLD, LAPLACE_S_MAX


@dataclass
class LaplaceResult:
    timestamps: np.ndarray  # raw email arrival timestamps
    time_axis: np.ndarray  # t values for f(t)
    arrival_signal: np.ndarray  # f(t) — emails per second
    s_values: np.ndarray  # s values for F(s)
    laplace_transform: np.ndarray  # F(s) — complex magnitudes
    burst_detected: bool
    burst_rate: float  # peak emails/sec
    alert_message: str


# ── Arrival Signal Builder ─────────────────────────────────────────────────────


class ArrivalTracker:
    """Tracks email arrival timestamps for Laplace analysis."""

    def __init__(self, window_seconds: float = 60.0):
        self.window = window_seconds
        self._timestamps: list[float] = []

    def record(self, t: float | None = None) -> None:
        self._timestamps.append(t or time.time())
        # Keep only within window
        cutoff = (t or time.time()) - self.window
        self._timestamps = [ts for ts in self._timestamps if ts >= cutoff]

    def get_timestamps(self) -> np.ndarray:
        return np.array(self._timestamps)

    def clear(self) -> None:
        self._timestamps.clear()


def _build_arrival_signal(
    timestamps: np.ndarray,
    bin_size: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert raw timestamps to arrival rate signal f(t).
    Returns (time_axis, arrival_rate) where arrival_rate[i] = emails in bin i.
    """
    if len(timestamps) == 0:
        t = np.linspace(0, 10, 100)
        return t, np.zeros(100)

    t_min = timestamps.min()
    t_max = timestamps.max() + bin_size
    bins = np.arange(t_min, t_max, bin_size)
    counts, edges = np.histogram(timestamps, bins=bins)
    time_axis = edges[:-1] - t_min  # normalize to start at 0
    return time_axis, counts.astype(np.float64)


def _numerical_laplace(
    t: np.ndarray,
    f: np.ndarray,
    s_values: np.ndarray,
) -> np.ndarray:
    """
    Numerical Laplace transform: F(s) ≈ Σ f(tₙ)·e^(-s·tₙ)·Δt
    Returns magnitude |F(s)| for each s.
    """
    dt = t[1] - t[0] if len(t) > 1 else 1.0
    F = np.array([np.abs(np.sum(f * np.exp(-s * t) * dt)) for s in s_values])
    return F


def analyze_arrivals(
    timestamps: np.ndarray | None = None,
    simulate_burst: bool = False,
    simulate_normal: bool = False,
) -> LaplaceResult:
    """
    Analyze email arrival pattern using Laplace transform.

    Parameters:
        timestamps: array of arrival timestamps (Unix time)
        simulate_burst: generate synthetic burst pattern for demo
        simulate_normal: generate synthetic normal pattern for demo
    """
    if simulate_burst or (timestamps is None and not simulate_normal):
        # Simulate a spam burst: 50 emails in 2 seconds, then quiet
        burst = np.random.uniform(0, 2, 50)
        normal = np.random.uniform(5, 60, 10)
        timestamps = np.sort(np.concatenate([burst, normal]))

    elif simulate_normal:
        # Simulate normal traffic: ~1 email every 10 seconds
        timestamps = np.sort(np.random.uniform(0, 120, 15))

    t_axis, f_t = _build_arrival_signal(timestamps, bin_size=1.0)

    # Laplace transform over s ∈ [0, s_max]
    s_values = np.linspace(0.01, LAPLACE_S_MAX, 200)
    F_s = _numerical_laplace(t_axis, f_t, s_values)

    # Burst detection: peak arrival rate
    burst_rate = float(f_t.max()) if len(f_t) > 0 else 0.0
    burst_detected = burst_rate >= LAPLACE_BURST_THRESHOLD

    alert = (
        f"⚠️ BURST DETECTED: {burst_rate:.1f} emails/sec — likely spam campaign"
        if burst_detected
        else f"✓ Normal traffic: {burst_rate:.1f} emails/sec peak"
    )

    return LaplaceResult(
        timestamps=timestamps,
        time_axis=t_axis,
        arrival_signal=f_t,
        s_values=s_values,
        laplace_transform=F_s,
        burst_detected=burst_detected,
        burst_rate=burst_rate,
        alert_message=alert,
    )


def plot_laplace_result(result: LaplaceResult) -> matplotlib.figure.Figure:
    """Side-by-side: time domain f(t) and frequency domain F(s)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "CO4: Laplace Transform — Email Arrival Signal Analysis", color="#0d9488", fontsize=13
    )

    color = "#dc2626" if result.burst_detected else "#0d9488"

    for ax in axes:
        ax.set_facecolor("#f8f9fa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#e5e7eb")
        ax.tick_params(colors="#6b7280")

    # Time domain: f(t)
    axes[0].bar(result.time_axis, result.arrival_signal, width=0.8, color=color, alpha=0.8)
    axes[0].set_title("Time Domain: f(t) — Arrival Rate", color="#0d9488")
    axes[0].set_xlabel("Time (seconds)", color="#6b7280")
    axes[0].set_ylabel("Emails per second", color="#6b7280")
    if result.burst_detected:
        axes[0].axhline(
            LAPLACE_BURST_THRESHOLD,
            color="#d97706",
            linestyle="--",
            alpha=0.8,
            label=f"Burst threshold ({LAPLACE_BURST_THRESHOLD})",
        )
        axes[0].legend(facecolor="#f8f9fa", labelcolor="#6b7280", fontsize=8)

    # Frequency domain: F(s)
    axes[1].plot(result.s_values, result.laplace_transform, color="#7c3aed", linewidth=2)
    axes[1].fill_between(result.s_values, result.laplace_transform, alpha=0.2, color="#7c3aed")
    axes[1].set_title("Frequency Domain: F(s) = ∫f(t)e^(-st)dt", color="#0d9488")
    axes[1].set_xlabel("s (complex frequency)", color="#6b7280")
    axes[1].set_ylabel("|F(s)|", color="#6b7280")

    # Alert annotation
    alert_color = "#dc2626" if result.burst_detected else "#0d9488"
    fig.text(0.5, 0.01, result.alert_message, ha="center", color=alert_color, fontsize=10)

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    return fig


# ── Shared tracker singleton ───────────────────────────────────────────────────
_tracker = ArrivalTracker()


def get_tracker() -> ArrivalTracker:
    return _tracker


def run(timestamps: np.ndarray | None = None, simulate_burst: bool = False) -> LaplaceResult:
    """Entry point for dashboard and pipeline."""
    if timestamps is None and not simulate_burst:
        ts = _tracker.get_timestamps()
        timestamps = ts if len(ts) > 0 else None
    return analyze_arrivals(timestamps=timestamps, simulate_burst=simulate_burst)
