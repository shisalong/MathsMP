"""
Email Spam Detection — Streamlit Entry Point
Run: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

from config.settings import ACTIVE_DATASET, COMPUTE_BACKEND, SMTP_HOST, SMTP_PORT
from dashboard.components.page_header import load_theme, render_page_header

st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_theme()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<div style='text-align:center;padding:10px 0;'>"
        "<span style='font-size:2rem;'>📧</span><br>"
        "<span style='font-weight:700;font-size:1.1rem;color:#0d9488;'>Spam Detection</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.caption("Navigate using the pages above ↑")
    st.divider()

    st.markdown("**System Info**")
    st.markdown(f"- Backend: `{COMPUTE_BACKEND}`")
    st.markdown(f"- Dataset: `{ACTIVE_DATASET}`")
    st.markdown(f"- SMTP: `{SMTP_HOST}:{SMTP_PORT}`")
    st.divider()

    st.markdown("**Pages**")
    st.markdown("🧮 **Math Subject** — PDE · Linear Algebra · PCA · Laplace · Least Squares")

# ── Home Page ──────────────────────────────────────────────────────────────────
render_page_header(
    title="Email Spam Detection System",
    subtitle="A mathematics-focused demonstration of spam detection concepts",
    gradient="135deg,#0d9488,#7c3aed",
    icon="📧",
)

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown(
        """
        <div class="co-card" style="padding:24px;border-radius:12px;
             background:#f8f9fa;
             border:1px solid #0d948844;">
            <h3 style="color:#0d9488;margin:0 0 8px 0;">🧮 Mathematics Subject</h3>
            <p style="color:#6b7280;font-size:0.9rem;margin:0 0 16px 0;">
                Demonstrates 5 mathematical concepts applied to spam detection.
            </p>
            <ul style="color:#111827;font-size:0.88rem;line-height:1.8;padding-left:18px;">
                <li><b>CO1</b> — PDE Image Denoising (Heat Equation)</li>
                <li><b>CO2</b> — Linear Transformation on Feature Vectors</li>
                <li><b>CO3</b> — PCA via Eigendecomposition</li>
                <li><b>CO4</b> — Laplace Transform on Arrival Signal</li>
                <li><b>CO5</b> — Least Squares Classifier</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="co-card" style="padding:24px;border-radius:12px;
             background:#f8f9fa;
             border:1px solid #0d948844;">
            <h3 style="color:#0d9488;margin:0 0 8px 0;">🧠 Why math?</h3>
            <p style="color:#6b7280;font-size:0.9rem;margin:0 0 16px 0;">
                This project focuses on explaining spam detection through core mathematical ideas.
            </p>
            <ul style="color:#111827;font-size:0.88rem;line-height:1.8;padding-left:18px;">
                <li><b>CO1</b> — PDE denoising for image spam</li>
                <li><b>CO2</b> — Linear transforms on feature vectors</li>
                <li><b>CO3</b> — PCA dimensionality reduction</li>
                <li><b>CO4</b> — Laplace transform for burst detection</li>
                <li><b>CO5</b> — Least squares classifier</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# ── Quick-start instructions ───────────────────────────────────────────────────
st.markdown("#### 🚀 Quick Start")
c1, c2, c3 = st.columns(3)
c1.info("**Step 1** — Select a subject page from the sidebar")
c2.info("**Step 2** — Use the Email Simulator to send test emails")
c3.info("**Step 3** — Click **▶ Run All COs** to see results")

st.divider()
st.caption(
    "Email Spam Detection System · Mathematics Demo · "
    f"Compute: `{COMPUTE_BACKEND}` · Dataset: `{ACTIVE_DATASET}`"
)


def main() -> None:
    """Entry point for `uv run run-dashboard`."""
    import subprocess
    import sys as _sys

    subprocess.run(
        [_sys.executable, "-m", "streamlit", "run", __file__],
        check=True,
    )
