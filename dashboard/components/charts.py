"""Reusable chart wrappers for the dashboard."""

import io

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st


def fig_to_streamlit(fig: matplotlib.figure.Figure) -> None:
    """Render a matplotlib figure in streamlit with tight layout."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    st.image(buf, width="stretch")
    plt.close(fig)


def plotly_light_layout(title: str = "") -> dict:
    """Base light layout for all plotly charts."""
    return dict(
        title=dict(text=title, font=dict(color="#0d9488", size=14)),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8f9fa",
        font=dict(color="#374151", family="Inter"),
        xaxis=dict(gridcolor="#e5e7eb", linecolor="#d1d5db"),
        yaxis=dict(gridcolor="#e5e7eb", linecolor="#d1d5db"),
        margin=dict(l=40, r=20, t=50, b=40),
    )


# Keep old name as alias so existing callers don't break
plotly_dark_layout = plotly_light_layout


def email_feed_chart(email_log: list[dict]) -> go.Figure:
    """Live email feed as a timeline scatter plot."""
    if not email_log:
        return go.Figure(layout=plotly_light_layout("No emails yet"))

    times = [e.get("time", i) for i, e in enumerate(email_log)]
    types = [e.get("type", "unknown") for e in email_log]
    ids = [e.get("id", f"email_{i}") for i, e in enumerate(email_log)]

    color_map = {
        "plain_spam": "#dc2626",
        "html_spam": "#ea580c",
        "image_spam": "#d97706",
        "burst_spam": "#db2777",
        "plain_ham": "#2563eb",
        "unknown": "#9ca3af",
    }
    colors = [color_map.get(t, "#9ca3af") for t in types]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=times,
            y=types,
            mode="markers",
            marker=dict(color=colors, size=10, symbol="circle"),
            text=ids,
            hovertemplate="<b>%{text}</b><br>Type: %{y}<br>Time: %{x}<extra></extra>",
        )
    )
    fig.update_layout(**plotly_light_layout("Live Email Feed"))
    return fig


def arrival_rate_chart(timestamps: list[float]) -> go.Figure:
    """Real-time email arrival rate bar chart."""
    if not timestamps:
        return go.Figure(layout=plotly_light_layout("Arrival Rate"))

    ts = np.array(timestamps)
    t_min = ts.min()
    bins = np.arange(t_min, ts.max() + 1, 1.0)
    counts, edges = np.histogram(ts, bins=bins)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=edges[:-1] - t_min,
            y=counts,
            marker_color="#7c3aed",
            name="Emails/sec",
        )
    )
    fig.update_layout(**plotly_light_layout("Email Arrival Rate (emails/sec)"))
    fig.update_xaxes(title_text="Time (seconds)")
    fig.update_yaxes(title_text="Count")
    return fig


def spam_ham_donut(spam_count: int, ham_count: int) -> go.Figure:
    """Donut chart showing spam vs ham ratio."""
    fig = go.Figure(
        go.Pie(
            labels=["Spam", "Ham"],
            values=[spam_count, ham_count],
            hole=0.6,
            marker=dict(colors=["#dc2626", "#2563eb"]),
            textfont=dict(color="#111827"),
        )
    )
    fig.update_layout(
        **plotly_light_layout("Spam / Ham Ratio"),
        showlegend=True,
        legend=dict(font=dict(color="#374151")),
        annotations=[
            dict(
                text=f"{spam_count + ham_count}<br>total",
                x=0.5,
                y=0.5,
                font_size=14,
                font_color="#0d9488",
                showarrow=False,
            )
        ],
    )
    return fig
