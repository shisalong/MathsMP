"""CO Result Card — expandable card component for displaying per-CO results."""

import matplotlib.figure
import streamlit as st

from dashboard.components.charts import fig_to_streamlit

CO_META = {
    # Math COs
    "math_co1": {
        "badge": "CO1",
        "title": "PDE Image Denoising",
        "subject": "Mathematics",
        "formula": "∂u/∂t = α∇²u  (Heat Equation)",
        "description": "Applies the 2D heat equation to denoise image spam attachments. "
        "The Laplacian ∇²u captures spatial variation — iterative diffusion smooths noise.",
        "icon": "🌡️",
    },
    "math_co2": {
        "badge": "CO2",
        "title": "Linear Transformation",
        "subject": "Mathematics",
        "formula": "v' = Tv  (T: Rⁿ → Rᵐ, QR orthogonal)",
        "description": "Applies a linear transformation matrix T to TF-IDF feature vectors. "
        "T is constructed via QR decomposition — orthogonal, norm-preserving.",
        "icon": "🔄",
    },
    "math_co3": {
        "badge": "CO3",
        "title": "PCA Dimensionality Reduction",
        "subject": "Mathematics",
        "formula": "C = (1/N)X̄ᵀX̄  →  Z = X̄Vₖ  (top-K eigenvectors)",
        "description": "Reduces 10,000-dim TF-IDF vectors to 50 principal components. "
        "Uses eigendecomposition of the covariance matrix — orthonormal basis projection.",
        "icon": "📉",
    },
    "math_co4": {
        "badge": "CO4",
        "title": "Laplace Transform",
        "subject": "Mathematics",
        "formula": "F(s) = ∫₀^∞ f(t)·e^(-st) dt  (burst detection)",
        "description": "Models email arrival rate as signal f(t). Laplace transform F(s) "
        "reveals frequency-domain patterns — spikes indicate spam burst campaigns.",
        "icon": "📡",
    },
    "math_co5": {
        "badge": "CO5",
        "title": "Least Squares Classifier",
        "subject": "Mathematics",
        "formula": "w = (XᵀX + λI)⁻¹Xᵀy  →  ŷ = Xw",
        "description": "Trains spam classifier using the normal equation. "
        "Minimizes ||Xw - y||² — closed-form solution, no iterative optimization needed.",
        "icon": "📐",
    },
}


def render_co_card(
    co_key: str,
    result_text: str | None = None,
    fig: matplotlib.figure.Figure | None = None,
    extra_data: dict | None = None,
    verdict: str | None = None,
    expanded: bool = False,
) -> None:
    """
    Render an expandable CO result card.

    Parameters:
        co_key: key from CO_META (e.g. "math_co1")
        result_text: summary text to show in the card
        fig: matplotlib figure to display
        extra_data: dict of {label: value} for metrics row
        verdict: "spam" | "ham" | None
        expanded: whether card starts expanded
    """
    meta = CO_META.get(co_key, {})
    icon = meta.get("icon", "📋")
    badge = meta.get("badge", "CO?")
    title = meta.get("title", co_key)
    formula = meta.get("formula", "")
    description = meta.get("description", "")

    label = f"{icon} **{badge}** — {title}"

    with st.expander(label, expanded=expanded):
        # Formula block
        st.markdown(
            f'<div class="co-formula">{formula}</div>',
            unsafe_allow_html=True,
        )

        # Description
        st.caption(description)

        # Metrics row
        if extra_data:
            cols = st.columns(len(extra_data))
            for col, (k, v) in zip(cols, extra_data.items(), strict=False):
                col.metric(k, v)

        # Result text
        if result_text:
            st.markdown(f"**Result:** {result_text}")

        # Verdict badge
        if verdict:
            color = "#dc2626" if verdict.lower() == "spam" else "#0d9488"
            st.markdown(
                f'<span style="background:{color};color:#ffffff;padding:4px 12px;'
                f'border-radius:4px;font-weight:700;font-family:monospace;">'
                f"▶ {verdict.upper()}</span>",
                unsafe_allow_html=True,
            )

        # Plot
        if fig is not None:
            fig_to_streamlit(fig)
