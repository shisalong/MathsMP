"""Pipeline Visualizer — animated step-by-step flow diagram for the dashboard."""

import streamlit as st
import streamlit.components.v1 as components

MATH_PIPELINE_STEPS = [
    {"id": "co1", "label": "CO1\nPDE Denoise", "color": "#7c3aed"},
    {"id": "co2", "label": "CO2\nLinear Transform", "color": "#00d4aa"},
    {"id": "co3", "label": "CO3\nPCA Reduce", "color": "#44aaff"},
    {"id": "co5", "label": "CO5\nLeast Squares", "color": "#ffaa00"},
    {"id": "result", "label": "RESULT\nSpam / Ham", "color": "#ff4444"},
]


def _build_pipeline_html(steps: list[dict], active_step: str | None = None) -> str:
    """Build an HTML pipeline flow diagram with optional active step highlight."""
    boxes = []
    for i, step in enumerate(steps):
        is_active = step["id"] == active_step
        border = f"2px solid {step['color']}" if is_active else "1px solid #d1d5db"
        bg = f"rgba({_hex_to_rgb(step['color'])}, 0.1)" if is_active else "#f8f9fa"
        glow = f"box-shadow: 0 0 16px {step['color']}44;" if is_active else ""
        label = step["label"].replace("\n", "<br>")

        box_html = f"""
        <div style="
            display:inline-flex; flex-direction:column; align-items:center;
            justify-content:center; width:110px; height:70px;
            background:{bg}; border:{border}; border-radius:10px;
            font-family:'JetBrains Mono',monospace; font-size:11px;
            color:{"#111827" if is_active else "#6b7280"};
            text-align:center; padding:6px; {glow}
            transition: all 0.3s ease;
        ">{label}</div>"""
        boxes.append(box_html)

        if i < len(steps) - 1:
            arrow_color = step["color"] if is_active else "#9ca3af"
            boxes.append(f"""
            <div style="
                display:inline-flex; align-items:center;
                color:{arrow_color}; font-size:20px; margin:0 4px;
            ">→</div>""")

    return f"""
    <div style="
        display:flex; align-items:center; flex-wrap:wrap; gap:4px;
        padding:16px; background:#ffffff; border-radius:12px;
        border:1px solid #e5e7eb;
    ">
        {"".join(boxes)}
    </div>
    """


def _hex_to_rgb(hex_color: str) -> str:
    """Convert #rrggbb to 'r, g, b' string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"{r}, {g}, {b}"


def render_math_pipeline(active_step: str | None = None) -> None:
    """Render the Math subject pipeline flow."""
    st.markdown("#### 🔬 Math Pipeline Flow")
    html = _build_pipeline_html(MATH_PIPELINE_STEPS, active_step)
    components.html(html, height=110)

    # CO4 Laplace runs in parallel — show separately
    st.caption(
        "⚡ CO4 (Laplace Transform) runs in parallel — monitors arrival timestamps continuously"
    )


def render_step_progress(current_step: int, total_steps: int, step_name: str) -> None:
    """Show a progress bar for the current pipeline step."""
    progress = current_step / total_steps
    st.progress(progress, text=f"Processing: **{step_name}** ({current_step}/{total_steps})")
