"""
Preprocessor — decodes MIME emails, strips HTML, tokenizes text,
and routes image attachments to the PDE module path.
"""

import html
import re
from dataclasses import dataclass, field
from email.message import Message
from pathlib import Path

from config.settings import SYNTHETIC_DIR


@dataclass
class ProcessedEmail:
    id: str
    subject: str
    body_text: str
    tokens: list[str]
    has_image: bool
    image_paths: list[Path] = field(default_factory=list)
    html_links: list[str] = field(default_factory=list)
    email_type: str = "unknown"
    raw_length: int = 0


_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "but",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "by",
    "from",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "could",
    "should",
    "may",
    "might",
    "shall",
    "can",
    "this",
    "that",
    "these",
    "those",
    "i",
    "you",
    "he",
    "she",
    "it",
    "we",
    "they",
    "my",
    "your",
    "his",
    "her",
    "its",
    "our",
    "their",
    "what",
    "which",
    "who",
    "not",
    "no",
    "so",
    "if",
    "as",
    "up",
    "out",
    "about",
    "into",
    "than",
    "then",
    "just",
    "also",
    "more",
    "very",
    "all",
    "any",
    "each",
    "both",
    "few",
}


def _strip_html(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _extract_links(html_text: str) -> list[str]:
    return re.findall(r'href=["\']([^"\']+)["\']', html_text, re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"\S+@\S+", " email ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if len(t) > 2 and t not in _STOPWORDS]


def _extract_body(message: Message) -> tuple[str, str, list[str]]:
    """Returns (plain_text, html_text, links)"""
    plain_parts = []
    html_parts = []
    links = []

    if message.is_multipart():
        for part in message.walk():
            ctype = part.get_content_type()
            if ctype == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    plain_parts.append(payload.decode("utf-8", errors="ignore"))
            elif ctype == "text/html":
                payload = part.get_payload(decode=True)
                if payload:
                    raw_html = payload.decode("utf-8", errors="ignore")
                    links.extend(_extract_links(raw_html))
                    html_parts.append(_strip_html(raw_html))
    else:
        payload = message.get_payload(decode=True)
        if payload:
            text = payload.decode("utf-8", errors="ignore")
            if message.get_content_type() == "text/html":
                links.extend(_extract_links(text))
                html_parts.append(_strip_html(text))
            else:
                plain_parts.append(text)

    body = " ".join(plain_parts) or " ".join(html_parts)
    return body, " ".join(html_parts), links


def _extract_images(message: Message, email_id: str) -> list[Path]:
    """Extracts image attachments and saves to synthetic dir for processing."""
    image_paths = []
    for part in message.walk():
        if part.get_content_maintype() == "image":
            payload = part.get_payload(decode=True)
            if payload:
                ext = part.get_content_subtype() or "png"
                fname = f"{email_id}_attachment.{ext}"
                out_path = SYNTHETIC_DIR / fname
                out_path.write_bytes(payload)
                image_paths.append(out_path)
    return image_paths


def preprocess(message: Message, email_id: str) -> ProcessedEmail:
    subject = message.get("Subject", "")
    email_type = message.get("X-Email-Type", "unknown")

    body_text, _html_text, links = _extract_body(message)
    image_paths = _extract_images(message, email_id)

    # Combine subject + body for full text
    full_text = f"{subject} {body_text}".strip()
    tokens = _tokenize(full_text)

    return ProcessedEmail(
        id=email_id,
        subject=subject,
        body_text=full_text,
        tokens=tokens,
        has_image=len(image_paths) > 0,
        image_paths=image_paths,
        html_links=links,
        email_type=email_type,
        raw_length=len(message.as_bytes()),
    )


def preprocess_text(text: str, doc_id: str = "doc_0") -> ProcessedEmail:
    """Convenience: preprocess raw text string directly (for dataset records)."""
    from email.mime.text import MIMEText

    msg = MIMEText(text, "plain")
    msg["Subject"] = ""
    msg["From"] = "dataset@local"
    msg["To"] = "inbox@local"
    return preprocess(msg, doc_id)
