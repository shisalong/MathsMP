"""
Local SMTP Server — aiosmtpd on localhost:1025
Stores received emails in an asyncio.Queue for the pipeline to consume.
Emits events: email_received, email_queued
"""

import asyncio
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from email.message import Message

from aiosmtpd.controller import Controller
from aiosmtpd.handlers import AsyncMessage
from rich.console import Console

from config.settings import SMTP_HOST, SMTP_PORT

console = Console()


@dataclass
class ReceivedEmail:
    id: str
    raw: bytes
    message: Message
    received_at: float = field(default_factory=time.time)
    email_type: str = "unknown"

    def __post_init__(self):
        self.email_type = self.message.get("X-Email-Type", "unknown")


class SpamDetectionHandler(AsyncMessage):
    """
    aiosmtpd handler — receives emails and puts them in the shared queue.
    Also calls registered listener callbacks for dashboard live feed.
    """

    def __init__(self, queue: asyncio.Queue, listeners: list[Callable] | None = None):
        super().__init__()
        self.queue = queue
        self.listeners = listeners or []
        self._counter = 0

    async def handle_message(self, message: Message) -> None:
        self._counter += 1
        email_id = f"email_{self._counter:06d}_{int(time.time())}"

        received = ReceivedEmail(
            id=email_id,
            raw=message.as_bytes(),
            message=message,
        )

        await self.queue.put(received)
        console.print(f"[cyan]📨 Received [{received.email_type}] → queued as {email_id}")

        for listener in self.listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(received)
                else:
                    listener(received)
            except Exception as e:
                console.print(f"[red]Listener error: {e}")


class SMTPServer:
    """
    Manages the aiosmtpd controller lifecycle.
    Runs in a background thread so it doesn't block the main process.
    """

    def __init__(self, host: str = SMTP_HOST, port: int = SMTP_PORT):
        self.host = host
        self.port = port
        self.queue: asyncio.Queue = asyncio.Queue()
        self.listeners: list[Callable] = []
        self._controller: Controller | None = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def add_listener(self, callback: Callable) -> None:
        self.listeners.append(callback)

    def start(self) -> None:
        handler = SpamDetectionHandler(self.queue, self.listeners)
        self._controller = Controller(handler, hostname=self.host, port=self.port)
        self._controller.start()
        console.print(f"[bold green]✓ SMTP Server running on {self.host}:{self.port}")

    def stop(self) -> None:
        if self._controller:
            self._controller.stop()
            console.print("[yellow]SMTP Server stopped")

    def get_queue(self) -> asyncio.Queue:
        return self.queue

    def is_running(self) -> bool:
        return self._controller is not None and self._controller.loop is not None


# ── Shared singleton for dashboard use ────────────────────────────────────────
_server_instance: SMTPServer | None = None


def get_server() -> SMTPServer:
    global _server_instance
    if _server_instance is None:
        _server_instance = SMTPServer()
    return _server_instance


def start_server() -> SMTPServer:
    server = get_server()
    server.start()
    return server


if __name__ == "__main__":
    import signal

    server = start_server()

    def _shutdown(sig, frame):
        server.stop()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _shutdown)
    console.print("[dim]Press Ctrl+C to stop the server...")

    # Keep alive
    try:
        while True:
            time.sleep(1)
    except SystemExit:
        pass
