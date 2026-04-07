"""
Math Results Section — renders all 5 Math CO result cards.
Reads exclusively from st.session_state. No computation here.
"""

import numpy as np
import streamlit as st

from dashboard.components.co_result_card import render_co_card


def render(expanded: bool = False) -> None:
    """Render all Math CO result cards from session state."""
    co1 = st.session_state.get("math_co1_result")
    co2 = st.session_state.get("math_co2_result")
    co3 = st.session_state.get("math_co3_result")
    co4 = st.session_state.get("math_co4_result")
    co5 = st.session_state.get("math_co5_result")

    if not any([co1, co2, co3, co4, co5]):
        return

    st.markdown("### 📊 CO Results")

    _render_co1(co1, expanded)
    _render_co2(co2, expanded)
    _render_co3(co3, expanded)
    _render_co5(co5, expanded)
    _render_co4(co4, expanded)


def _render_co1(result, expanded: bool) -> None:
    if not result:
        return
    from math_module.co1_pde_image import plot_pde_result

    render_co_card(
        "math_co1",
        result_text=f"Denoised in {result.iterations} iterations (α={result.alpha})",
        fig=plot_pde_result(result),
        extra_data={
            "Iterations": str(result.iterations),
            "Alpha (α)": str(result.alpha),
            "Final MSE": f"{result.convergence[-1]:.6f}",
        },
        expanded=expanded,
    )


def _render_co2(result, expanded: bool) -> None:
    if not result:
        return
    from math_module.co2_linear_transform import plot_transform_result

    render_co_card(
        "math_co2",
        result_text=f"Transformed {result.input_dim}-dim → {result.output_dim}-dim",
        fig=plot_transform_result(result),
        extra_data={
            "Input Dim": str(result.input_dim),
            "Output Dim": str(result.output_dim),
            "Matrix Shape": str(result.transform_matrix.shape),
        },
        expanded=expanded,
    )


def _render_co3(result, expanded: bool) -> None:
    if not result:
        return
    from math_module.co3_pca import plot_pca_result

    var_95 = int(np.searchsorted(result.cumulative_variance, 0.95)) + 1
    render_co_card(
        "math_co3",
        result_text=f"{result.n_components} components | {result.cumulative_variance[-1] * 100:.1f}% variance retained",
        fig=plot_pca_result(result),
        extra_data={
            "Components": str(result.n_components),
            "Variance Kept": f"{result.cumulative_variance[-1] * 100:.1f}%",
            "PCs for 95%": str(var_95),
        },
        expanded=expanded,
    )


def _render_co5(result, expanded: bool) -> None:
    if not result:
        return
    from math_module.co5_least_squares import plot_least_squares_result

    render_co_card(
        "math_co5",
        result_text=f"Accuracy: {result.accuracy:.1%} | {result.n_samples} test samples",
        fig=plot_least_squares_result(result),
        extra_data={
            "Accuracy": f"{result.accuracy:.1%}",
            "Features": str(result.n_features),
            "Samples": str(result.n_samples),
        },
        verdict="spam" if result.accuracy > 0.5 else "ham",
        expanded=expanded,
    )


def _render_co4(result, expanded: bool) -> None:
    if not result:
        return
    from math_module.co4_laplace import plot_laplace_result

    render_co_card(
        "math_co4",
        result_text=result.alert_message,
        fig=plot_laplace_result(result),
        extra_data={
            "Peak Rate": f"{result.burst_rate:.1f} emails/sec",
            "Burst Detected": "⚠️ YES" if result.burst_detected else "✓ NO",
        },
        verdict="spam" if result.burst_detected else "ham",
        expanded=expanded,
    )
