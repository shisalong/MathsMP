"""
Central configuration for Email Spam Detection System.
All modules import from here — never hardcode paths or settings elsewhere.
"""

import os
import platform
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / os.getenv("DATA_DIR", "data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
CONFIG_DIR = ROOT_DIR / "config"
DATASETS_CONFIG = CONFIG_DIR / "datasets.yaml"

# Ensure data dirs exist
for _dir in [RAW_DIR, PROCESSED_DIR, SYNTHETIC_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ── SMTP Simulator ─────────────────────────────────────────────────────────────
SMTP_HOST = os.getenv("SMTP_HOST", "localhost")
SMTP_PORT = int(os.getenv("SMTP_PORT", "1025"))

# ── Dataset ────────────────────────────────────────────────────────────────────
ACTIVE_DATASET = os.getenv("ACTIVE_DATASET", "sms_spam")

# ── Feature Engineering ────────────────────────────────────────────────────────
TFIDF_MAX_FEATURES = 10_000  # TF-IDF vocabulary size
PCA_N_COMPONENTS = 50  # PCA output dimensions
LEAST_SQUARES_THRESHOLD = 0.5  # spam probability cutoff

# ── Laplace Transform ──────────────────────────────────────────────────────────
LAPLACE_S_MAX = 10.0  # max s value for F(s) computation
LAPLACE_BURST_THRESHOLD = 5.0  # emails/sec spike to trigger burst alert

# ── Synthetic Image Generation ─────────────────────────────────────────────────
SYNTHETIC_IMAGE_SIZE = (400, 200)  # width x height pixels
SYNTHETIC_NOISE_DENSITY = 0.05  # salt-and-pepper noise ratio (5%)

# ── Tesseract OCR ──────────────────────────────────────────────────────────────
TESSERACT_PATH = os.getenv("TESSERACT_PATH", "")
if TESSERACT_PATH:
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


# ── Compute Backend ────────────────────────────────────────────────────────────
# Windows Intel Xe  → numba CPU parallel JIT
# macOS M4          → numpy vectorized (Metal not directly accessible)
def _detect_backend() -> str:
    system = platform.system()
    if system == "Darwin":
        return "numpy"
    try:
        import numba  # noqa: F401

        return "numba"
    except ImportError:
        return "numpy"


COMPUTE_BACKEND: str = _detect_backend()

# ── Dashboard ──────────────────────────────────────────────────────────────────
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8501"))
SHOW_MATH = os.getenv("SHOW_MATH", "true").lower() == "true"

# ── Logging ────────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


# ── Summary (printed on import during dev) ─────────────────────────────────────
def print_config() -> None:
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="[bold teal]Spam Detection Config[/]", show_header=True)
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    rows = [
        ("Platform", platform.system()),
        ("Compute Backend", COMPUTE_BACKEND),
        ("Active Dataset", ACTIVE_DATASET),
        ("SMTP", f"{SMTP_HOST}:{SMTP_PORT}"),
        ("TF-IDF Features", str(TFIDF_MAX_FEATURES)),
        ("PCA Components", str(PCA_N_COMPONENTS)),
        ("Data Dir", str(DATA_DIR)),
        ("Show Math", str(SHOW_MATH)),
    ]
    for k, v in rows:
        table.add_row(k, v)
    console.print(table)


if __name__ == "__main__":
    print_config()
