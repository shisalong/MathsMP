"""
Math Pipeline Runner — executes all 5 Math COs in sequence.
Stores results in st.session_state. Pages only call run() and read state.
"""

import numpy as np
import streamlit as st

from dashboard.components.pipeline_visualizer import render_step_progress

_STATE_KEYS = [
    "math_co1_result",
    "math_co2_result",
    "math_co3_result",
    "math_co4_result",
    "math_co5_result",
]


def clear_results() -> None:
    for key in [*_STATE_KEYS, "math_results_ready", "math_active_step"]:
        st.session_state.pop(key, None)


def run(X: np.ndarray, y: np.ndarray) -> None:
    """
    Run all 5 Math COs on the given feature matrix X and labels y.
    Results are stored in st.session_state under _STATE_KEYS.
    """
    # CO1 — PDE Image Denoising (independent of X/y — works on image attachment)
    st.session_state["math_active_step"] = "co1"
    render_step_progress(1, 5, "CO1: PDE Image Denoising")
    from math_module.co1_pde_image import run as _run

    st.session_state["math_co1_result"] = _run(iterations=15)

    # CO2 — Linear Transformation on feature matrix
    st.session_state["math_active_step"] = "co2"
    render_step_progress(2, 5, "CO2: Linear Transformation")
    from math_module.co2_linear_transform import run as _run

    co2 = _run(X, labels=y)
    st.session_state["math_co2_result"] = co2

    # CO3 — PCA on transformed vectors
    st.session_state["math_active_step"] = "co3"
    render_step_progress(3, 5, "CO3: PCA Dimensionality Reduction")
    from math_module.co3_pca import run as _run

    co3 = _run(co2.transformed_vectors, n_components=50, labels=y)
    st.session_state["math_co3_result"] = co3

    # CO5 — Least Squares Classifier on PCA-reduced features
    st.session_state["math_active_step"] = "co5"
    render_step_progress(4, 5, "CO5: Least Squares Classifier")
    from math_module.co5_least_squares import run as _run

    split = int(len(y) * 0.8)
    st.session_state["math_co5_result"] = _run(
        co3.reduced_matrix[:split],
        y[:split],
        co3.reduced_matrix[split:],
        y[split:],
    )

    # CO4 — Laplace Transform on arrival signal (simulated burst)
    st.session_state["math_active_step"] = "co4"
    render_step_progress(5, 5, "CO4: Laplace Transform")
    from math_module.co4_laplace import run as _run

    st.session_state["math_co4_result"] = _run(simulate_burst=True)

    st.session_state["math_active_step"] = "result"
    st.session_state["math_results_ready"] = True
