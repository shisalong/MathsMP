"""Email Simulator UI — send controls + live email feed for the dashboard."""

import threading
import time

import pandas as pd
import streamlit as st

from config.settings import SMTP_HOST, SMTP_PORT
from dashboard.components.charts import spam_ham_donut


def _is_smtp_running() -> bool:
    """Quick check if the SMTP server is accepting connections."""
    import socket

    try:
        with socket.create_connection((SMTP_HOST, SMTP_PORT), timeout=1):
            return True
    except OSError:
        return False


def _send_emails_background(
    email_type: str, count: int, delay: float, log_list: list
) -> None:
    """Send emails in a background thread, recording each sent email into log_list."""
    from simulator.send_emails import send_emails

    sent = send_emails(email_type, count, delay, SMTP_HOST, SMTP_PORT)
    verdict = "spam" if "spam" in email_type else "ham"
    for i in range(sent):
        log_list.append(
            {
                "id": f"{email_type}_{i + 1:04d}",
                "type": email_type,
                "verdict": verdict,
                "time": time.strftime("%H:%M:%S"),
            }
        )


def render_simulator_panel(key_prefix: str = "sim") -> None:
    """
    Renders the email simulator control panel.
    key_prefix: unique prefix to avoid streamlit key conflicts between pages.
    """
    st.markdown("### 📨 Email Simulator")

    if not _is_smtp_running():
        st.warning(
            f"⚠️ SMTP server not running on `{SMTP_HOST}:{SMTP_PORT}`.  \n"
            "Start it in a separate terminal:  \n"
            "`uv run python -m simulator.smtp_server`  \n\n"
            "The **▶ Run All COs** button works without the SMTP server — "
            "only the email simulator below needs it.",
        )

    st.caption("Send test emails to the local SMTP server and watch the pipeline process them.")

    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        email_type = st.selectbox(
            "Email Type",
            options=[
                "plain_spam",
                "plain_ham",
                "html_spam",
                "image_spam",
                "burst_spam",
                "batch_1000",
            ],
            key=f"{key_prefix}_type",
            help="Select the type of email to simulate",
        )

    with col2:
        count = st.number_input(
            "Count",
            min_value=1,
            max_value=1000,
            value=5 if email_type != "batch_1000" else 1000,
            key=f"{key_prefix}_count",
            disabled=(email_type == "batch_1000"),
        )

    with col3:
        delay = st.number_input(
            "Delay (s)",
            min_value=0.0,
            max_value=2.0,
            value=0.02 if email_type == "burst_spam" else 0.0,
            step=0.01,
            key=f"{key_prefix}_delay",
        )

    col_btn1, col_btn2 = st.columns(2)

    with col_btn1:
        if st.button("▶ Send", key=f"{key_prefix}_send", use_container_width=True):
            actual_count = 1000 if email_type == "batch_1000" else count

            # Shared list for the background thread to write into
            if "email_log" not in st.session_state:
                st.session_state["email_log"] = []
            if "spam_count" not in st.session_state:
                st.session_state["spam_count"] = 0
            if "ham_count" not in st.session_state:
                st.session_state["ham_count"] = 0

            log_list = st.session_state["email_log"]
            prev_len = len(log_list)

            thread = threading.Thread(
                target=_send_emails_background,
                args=(email_type, actual_count, delay, log_list),
                daemon=True,
            )
            thread.start()
            thread.join(timeout=30)  # wait for send to finish so feed updates

            # Update counters from newly added entries
            for entry in log_list[prev_len:]:
                if entry["verdict"] == "spam":
                    st.session_state["spam_count"] += 1
                else:
                    st.session_state["ham_count"] += 1

            st.session_state[f"{key_prefix}_last_send"] = {
                "type": email_type,
                "count": actual_count,
                "time": time.time(),
            }
            st.success(f"✓ Sent {actual_count} × [{email_type}] emails to SMTP server")

    with col_btn2:
        if st.button("🔄 Reset", key=f"{key_prefix}_reset", use_container_width=True):
            for key in ["email_log", "spam_count", "ham_count"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

    # ── Live Email Feed ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 📋 Live Email Feed")

    email_log = st.session_state.get("email_log", [])

    if email_log:
        df = pd.DataFrame(email_log[-50:])  # show last 50
        st.dataframe(
            df,
            width="stretch",
            height=200,
            column_config={
                "id": st.column_config.TextColumn("Email ID", width="medium"),
                "type": st.column_config.TextColumn("Type", width="small"),
                "verdict": st.column_config.TextColumn("Verdict", width="small"),
                "time": st.column_config.TextColumn("Time", width="small"),
            },
        )
    else:
        st.info("No emails received yet. Send some emails above to start the simulation.")


def render_stats_row(key_prefix: str = "sim") -> None:
    """Render spam/ham count metrics and donut chart."""
    spam_count = st.session_state.get("spam_count", 0)
    ham_count = st.session_state.get("ham_count", 0)
    total = spam_count + ham_count
    rate = f"{spam_count / total * 100:.1f}%" if total > 0 else "0%"

    r1c1, r1c2 = st.columns(2)
    r1c1.metric("Total", total)
    r1c2.metric("Spam Rate", rate)
    r2c1, r2c2 = st.columns(2)
    r2c1.metric("Spam", spam_count)
    r2c2.metric("Ham", ham_count)

    if total > 0:
        fig = spam_ham_donut(spam_count, ham_count)
        st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_donut")


def add_to_email_log(email_id: str, email_type: str, verdict: str) -> None:
    """Add a processed email to the session state log."""
    if "email_log" not in st.session_state:
        st.session_state["email_log"] = []
    if "spam_count" not in st.session_state:
        st.session_state["spam_count"] = 0
    if "ham_count" not in st.session_state:
        st.session_state["ham_count"] = 0

    st.session_state["email_log"].append(
        {
            "id": email_id,
            "type": email_type,
            "verdict": verdict,
            "time": time.strftime("%H:%M:%S"),
        }
    )

    if verdict == "spam":
        st.session_state["spam_count"] += 1
    else:
        st.session_state["ham_count"] += 1
