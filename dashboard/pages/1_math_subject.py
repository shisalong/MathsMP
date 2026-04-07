"""
Page 1 — Mathematics Subject
Thin orchestrator: delegates to components, runner, and sections.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st

import dashboard.math_pipeline_runner as runner
import dashboard.sections.math_results as math_results
from dashboard.components.email_simulator_ui import render_simulator_panel, render_stats_row
from dashboard.components.page_header import load_theme, render_page_header
from dashboard.components.pipeline_visualizer import render_math_pipeline
from dashboard.data_loader import get_data, get_dataset_size

from config.settings import SHOW_MATH

st.set_page_config(page_title="Math Subject — Spam Detection", page_icon="🧮", layout="wide")
load_theme()

if not SHOW_MATH:
    st.info("🧮 Math Subject is disabled. Set `SHOW_MATH=true` in `.env` and restart the dashboard.")
    st.stop()

render_page_header(
    title="Mathematics Subject",
    subtitle="Email Spam Detection via PDEs · Linear Algebra · Laplace Transform · Least Squares",
    gradient="135deg,#0d9488,#7c3aed",
    icon="🧮",
)

# ── Top layout: Simulator (left) | Pipeline + Controls (right) ────────────────
left, right = st.columns([1, 2])

with left:
    render_simulator_panel(key_prefix="math")
    st.divider()
    render_stats_row(key_prefix="math")

with right:
    render_math_pipeline(active_step=st.session_state.get("math_active_step"))
    st.divider()

    st.markdown("#### ⚡ Run Full Math Pipeline")
    st.caption("Runs all 5 COs end-to-end and displays results below.")

    c1, c2, c3 = st.columns(3)
    use_demo = c2.checkbox("Demo data (no download needed)", value=True, key="math_demo")
    if use_demo:
        max_samples = 2000
    else:
        max_samples = get_dataset_size() or 2000
    n_samples = c1.slider("Samples", 100, max_samples, min(500, max_samples), 100, key="math_samples")
    run_btn = c3.button("▶ Run All COs", key="math_run", use_container_width=True)

st.divider()

# ── Execute pipeline on button click ──────────────────────────────────────────
if run_btn:
    runner.clear_results()
    data = get_data(use_demo, n_samples)
    if data is not None:
        X, y = data
        with st.spinner("Running Math pipeline..."):
            runner.run(X, y)
        st.rerun()

# ── Render results (reads from session_state) ─────────────────────────────────
if st.session_state.get("math_results_ready"):
    math_results.render(expanded=False)
