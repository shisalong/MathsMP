"""
Send Emails CLI — sends test emails to the local SMTP server.
Usage:
    uv run python -m simulator.send_emails --type plain_spam --count 5
    uv run python -m simulator.send_emails --type burst_spam --count 50 --delay 0.02
    uv run python -m simulator.send_emails --type image_spam --count 3
    uv run python -m simulator.send_emails --type batch_1000
"""

import argparse
import smtplib
import sys
import time

from rich.console import Console
from rich.progress import track

from config.settings import SMTP_HOST, SMTP_PORT
from simulator.email_builder import (
    RECEIVER,
    SENDER,
    build_batch_1000,
    build_burst_spam,
    build_html_spam,
    build_image_spam,
    build_plain_ham,
    build_plain_spam,
)

console = Console()

EMAIL_BUILDERS = {
    "plain_spam": lambda count, **_: [build_plain_spam() for _ in range(count)],
    "plain_ham": lambda count, **_: [build_plain_ham() for _ in range(count)],
    "html_spam": lambda count, **_: [build_html_spam() for _ in range(count)],
    "image_spam": lambda count, **_: [build_image_spam() for _ in range(count)],
    "burst_spam": lambda count, **_: build_burst_spam(count),
    "batch_1000": lambda **_: build_batch_1000(),
}


def send_emails(
    email_type: str,
    count: int = 1,
    delay: float = 0.0,
    host: str = SMTP_HOST,
    port: int = SMTP_PORT,
) -> int:
    builder = EMAIL_BUILDERS.get(email_type)
    if not builder:
        console.print(f"[red]Unknown email type: {email_type}")
        console.print(f"[yellow]Available: {', '.join(EMAIL_BUILDERS.keys())}")
        return 0

    if email_type == "batch_1000":
        emails = builder()
        count = len(emails)
    else:
        emails = builder(count=count)

    console.print(f"[bold cyan]Sending {len(emails)} [{email_type}] emails to {host}:{port}")

    sent = 0
    failed = 0

    try:
        with smtplib.SMTP(host, port) as smtp:
            for msg in track(emails, description=f"[cyan]Sending {email_type}..."):
                try:
                    smtp.sendmail(SENDER, RECEIVER, msg.as_string())
                    sent += 1
                    if delay > 0:
                        time.sleep(delay)
                except Exception as e:
                    console.print(f"[red]Send failed: {e}")
                    failed += 1
    except ConnectionRefusedError:
        console.print(f"[bold red]✗ Cannot connect to SMTP server at {host}:{port}")
        console.print("[yellow]Make sure the SMTP server is running:")
        console.print("[dim]  uv run python -m simulator.smtp_server")
        return 0

    console.print(f"[bold green]✓ Sent: {sent}  Failed: {failed}")
    return sent


def main():
    parser = argparse.ArgumentParser(
        description="Send test emails to the local spam detection SMTP server"
    )
    parser.add_argument(
        "--type",
        default="plain_spam",
        choices=list(EMAIL_BUILDERS.keys()),
        help="Type of email to send",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=1,
        help="Number of emails to send (ignored for batch_1000)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Delay in seconds between emails (use 0.02 for burst simulation)",
    )
    parser.add_argument("--host", default=SMTP_HOST, help="SMTP server host")
    parser.add_argument("--port", type=int, default=SMTP_PORT, help="SMTP server port")

    args = parser.parse_args()
    result = send_emails(args.type, args.count, args.delay, args.host, args.port)
    sys.exit(0 if result > 0 else 1)


if __name__ == "__main__":
    main()
