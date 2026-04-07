"""Reusable page header component."""

from pathlib import Path

import streamlit as st


def load_theme() -> None:
    css_path = Path(__file__).parent.parent / "styles" / "theme.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


def render_page_header(
    title: str,
    subtitle: str,
    gradient: str = "135deg,#0d9488,#7c3aed",
    icon: str = "",
) -> None:
    st.markdown(
        f"""
        <div style="padding:20px 0 10px 0;">
            <span style="background:linear-gradient({gradient});
                -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                font-size:2rem;font-weight:700;font-family:Inter,sans-serif;">
                {icon} {title}
            </span>
            <p style="color:#6b7280;margin-top:4px;font-size:0.95rem;">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
