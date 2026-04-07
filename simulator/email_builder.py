"""
Email Builder — constructs all 6 email types for simulation.
Also handles synthetic image spam generation via Pillow.
"""

import random
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from config.settings import SYNTHETIC_DIR, SYNTHETIC_IMAGE_SIZE, SYNTHETIC_NOISE_DENSITY
from simulator.templates.ham_texts import HAM_BODIES, HAM_SUBJECTS
from simulator.templates.spam_texts import SPAM_BODIES, SPAM_SUBJECTS

SENDER = "simulator@spam-detection.local"
RECEIVER = "inbox@spam-detection.local"


def _random_spam() -> tuple[str, str]:
    return random.choice(SPAM_SUBJECTS), random.choice(SPAM_BODIES)


def _random_ham() -> tuple[str, str]:
    return random.choice(HAM_SUBJECTS), random.choice(HAM_BODIES)


def _base_message(subject: str, sender: str = SENDER, receiver: str = RECEIVER) -> MIMEMultipart:
    msg = MIMEMultipart("mixed")
    msg["From"] = sender
    msg["To"] = receiver
    msg["Subject"] = subject
    return msg


# ── Email Type Builders ────────────────────────────────────────────────────────


def build_plain_spam() -> MIMEMultipart:
    subject, body = _random_spam()
    msg = _base_message(subject)
    msg.attach(MIMEText(body, "plain"))
    msg["X-Email-Type"] = "plain_spam"
    return msg


def build_plain_ham() -> MIMEMultipart:
    subject, body = _random_ham()
    msg = _base_message(subject)
    msg.attach(MIMEText(body, "plain"))
    msg["X-Email-Type"] = "plain_ham"
    return msg


def build_html_spam() -> MIMEMultipart:
    subject, body = _random_spam()
    html = f"""
    <html><body>
    <h1 style="color:red;">🎉 YOU ARE A WINNER!</h1>
    <p>{body.replace(chr(10), "<br>")}</p>
    <a href="http://click-here-now.spam.com" style="display:none;">hidden link</a>
    <img src="http://tracker.spam.com/pixel.gif" width="1" height="1">
    <p><a href="http://claim-prize.phishing.net/claim?id=XYZ">CLICK HERE TO CLAIM</a></p>
    </body></html>
    """
    msg = _base_message(subject)
    msg.attach(MIMEText(html, "html"))
    msg["X-Email-Type"] = "html_spam"
    return msg


def build_image_spam() -> MIMEMultipart:
    """Generates a synthetic noisy image with spam text and attaches it."""
    subject = random.choice(SPAM_SUBJECTS)
    spam_text = random.choice(SPAM_BODIES)[:200]

    img_path = _generate_synthetic_image(spam_text)

    msg = _base_message(subject)
    msg.attach(MIMEText("Please see the attached image for details.", "plain"))

    with open(img_path, "rb") as f:
        img_data = f.read()
    img_part = MIMEImage(img_data, name=img_path.name)
    img_part.add_header("Content-Disposition", "attachment", filename=img_path.name)
    msg.attach(img_part)
    msg["X-Email-Type"] = "image_spam"
    msg["X-Image-Path"] = str(img_path)
    return msg


def build_burst_spam(count: int = 50) -> list[MIMEMultipart]:
    """Returns a list of spam emails for burst simulation."""
    return [build_plain_spam() for _ in range(count)]


def build_batch_1000() -> list[MIMEMultipart]:
    """Returns 1000 mixed spam/ham emails for batch/parallel benchmark."""
    emails = []
    for i in range(1000):
        emails.append(build_plain_spam() if i % 2 == 0 else build_plain_ham())
    random.shuffle(emails)
    return emails


# ── Synthetic Image Generator ──────────────────────────────────────────────────


def _generate_synthetic_image(spam_text: str, filename: str | None = None) -> Path:
    """
    Generates a noisy image with spam text rendered on it.
    Adds salt-and-pepper noise for PDE denoising (Math CO1) to work on.
    """
    width, height = SYNTHETIC_IMAGE_SIZE

    # Background: random dark color
    bg_color = (
        random.randint(200, 255),
        random.randint(200, 255),
        random.randint(200, 255),
    )
    img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)

    # Render spam text in red/dark color
    text_color = (random.randint(0, 100), 0, random.randint(0, 100))
    lines = [spam_text[i : i + 40] for i in range(0, min(len(spam_text), 200), 40)]
    y = 10
    for line in lines[:5]:
        draw.text((10, y), line, fill=text_color)
        y += 30

    # Add Gaussian blur (simulates real-world image degradation)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))

    # Add salt-and-pepper noise
    img_array = np.array(img, dtype=np.float32)
    noise_mask = np.random.random(img_array.shape[:2])
    img_array[noise_mask < SYNTHETIC_NOISE_DENSITY / 2] = 0  # pepper
    img_array[noise_mask > 1 - SYNTHETIC_NOISE_DENSITY / 2] = 255  # salt
    img = Image.fromarray(img_array.astype(np.uint8))

    # Save
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    fname = filename or f"spam_image_{random.randint(1000, 9999)}.png"
    out_path = SYNTHETIC_DIR / fname
    img.save(out_path)
    return out_path


def get_email_type(msg: MIMEMultipart) -> str:
    return msg.get("X-Email-Type", "unknown")
