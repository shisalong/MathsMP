# Email Spam Detection System

A mathematics-focused demonstration of email spam detection — built as a Streamlit app that explains core concepts via **PDEs**, **Linear Algebra**, **PCA**, **Laplace Transform**, and **Least Squares**.

---

## System Requirements

| Platform | CPU | RAM | GPU |
|----------|-----|-----|-----|
| Windows 11 | Intel i7-1265U (10c/12t) | 32 GB | Intel Iris Xe (no CUDA needed) |
| macOS M4 / M5 | Apple Silicon | 16 GB+ | Metal (unused — numpy path) |

- Python **3.11+**
- [uv](https://docs.astral.sh/uv/) **0.7+**
- Tesseract OCR *(optional — only needed for image email OCR)*

### Tesseract OCR Install (optional)

```bash
# Windows
winget install UB-Mannheim.TesseractOCR
# Default install path: C:\Program Files\Tesseract-OCR\tesseract.exe

# macOS
brew install tesseract
```

Then set in `.env`:
```
TESSERACT_PATH=C:\Program Files\Tesseract-OCR\tesseract.exe   # Windows
TESSERACT_PATH=/usr/local/bin/tesseract                        # macOS
```

If `TESSERACT_PATH` is not set, image OCR is silently skipped — all other features work normally.

---

## macOS Apple Silicon Setup (M4 / M5)

This section covers everything specific to running on Apple Silicon. Python 3.11 is already installed — follow these steps.

### Step 1 — Install Homebrew (if not already installed)

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

After install, follow the instructions printed in the terminal to add Homebrew to your PATH. Then verify:

```bash
brew --version
```

### Step 2 — Install uv

```bash
brew install uv
```

Or via the official installer:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Verify:

```bash
uv --version
# Expected: uv 0.7.x
```

### Step 3 — Clone and install

```bash
git clone <repo-url>
cd email-spam-detection
uv sync
```

`uv sync` on macOS Apple Silicon will:
- Use your existing Python 3.11 installation
- Install all packages with native arm64 wheels
- **Skip `numba`** automatically — it is not needed on macOS (numpy vectorized path is used instead)
- Install `opencv-python-headless` instead of `opencv-python` — avoids GUI display dependency issues on macOS

### Step 4 — Create .env

```bash
cp .env.example .env
```

No changes needed — defaults work on macOS.

Optionally add Tesseract path if you installed it:

```bash
brew install tesseract
```

Then in `.env`:
```
TESSERACT_PATH=/usr/local/bin/tesseract
```

> On Apple Silicon with Homebrew, tesseract may be at `/opt/homebrew/bin/tesseract` instead. Run `which tesseract` to find the exact path.

### Step 5 — Verify

```bash
uv run python -c "from config.settings import print_config; print_config()"
```

Expected output on macOS:

```
         Spam Detection Config
┌──────────────────┬──────────────────┐
│ Setting          │ Value            │
├──────────────────┼──────────────────┤
│ Platform         │ Darwin           │
│ Compute Backend  │ numpy            │  ← numpy on macOS, not numba
│ Active Dataset   │ sms_spam         │
│ SMTP             │ localhost:1025   │
│ TF-IDF Features  │ 10000            │
│ PCA Components   │ 50               │
│ Data Dir         │ data             │
└──────────────────┴──────────────────┘
```

The key line is `Compute Backend: numpy` — this confirms macOS is using the correct path.

### Step 6 — Start the dashboard

```bash
uv run streamlit run dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501) in Safari or Chrome.

### What is different on macOS vs Windows

| Feature | Windows | macOS M4/M5 |
|---------|---------|-------------|
| Compute backend | `numba` (CPU parallel JIT) | `numpy` (vectorized BLAS) |
| numba installed | Yes | No (skipped automatically) |
| opencv package | `opencv-python` | `opencv-python-headless` |
| Tesseract path | `C:\Program Files\Tesseract-OCR\tesseract.exe` | `/opt/homebrew/bin/tesseract` |
| Results identical | ✅ Yes | ✅ Yes |

> The numpy vectorized path on Apple Silicon is often **faster** than numba for many workloads because Apple's BLAS implementation (Accelerate framework) is highly optimised for M-series chips.

### Troubleshooting macOS

**`uv sync` fails with `No solution found`**
This usually means a package wheel is not available for arm64. Run:
```bash
uv sync --verbose 2>&1 | grep -i error
```
If `opencv-python` is the issue, it is already switched to `opencv-python-headless` in `pyproject.toml` which has arm64 wheels.

**`brew: command not found` after Homebrew install**
Add Homebrew to your shell PATH. For Apple Silicon the path is `/opt/homebrew/bin`:
```bash
echo 'export PATH="/opt/homebrew/bin:$PATH"' >> ~/.zshrc
source ~/.zshrc
```

**`python3.11: command not found`**
uv manages Python automatically. You do not need Python in your PATH:
```bash
uv run python --version   # uses uv-managed Python
```

**Port 1025 permission denied on macOS**
macOS restricts ports below 1024 but 1025 should be fine. If you see this error:
```bash
# Check if something else is using port 1025
lsof -i :1025
# If occupied, change SMTP_PORT in .env to 1026 or higher
```

**`tesseract` not found at `/usr/local/bin/tesseract`**
On Apple Silicon, Homebrew installs to `/opt/homebrew` not `/usr/local`:
```bash
which tesseract
# Copy the output path into TESSERACT_PATH in .env
```

---

## Setup

### 1. Clone & enter project

```bash
git clone <repo-url>
cd email-spam-detection
```

### 2. Install dependencies

```bash
uv sync
```

This installs all 67 packages into `.venv/` and registers the project entry points.

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env as needed — defaults work out of the box
```

Key `.env` variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `ACTIVE_DATASET` | `sms_spam` | Dataset to use (`sms_spam`, `spam_assassin`, `enron`, `ling_spam`, `trec_2007`) |
| `SMTP_HOST` | `localhost` | Local SMTP simulator host |
| `SMTP_PORT` | `1025` | Local SMTP simulator port |
| `TESSERACT_PATH` | *(empty)* | Full path to `tesseract` binary — see above |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

### 4. (Optional) Download dataset

The dashboard uses **synthetic demo data by default** — no download needed. Demo mode generates a `(n_samples, 500)` float32 feature matrix with a 60/40 ham/spam split.

To use real SMS Spam Collection data (~500 KB):

```bash
uv run download-data
```

This downloads, extracts, and normalizes the dataset to `data/processed/sms_spam.parquet`.

---

## Running the Dashboard

```bash
uv run streamlit run dashboard/app.py
```

Or via the project script:

```bash
uv run run-dashboard
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Usage

1. **Home page** — overview and quick-start guide
2. **🧮 Math Subject** page — run the Math pipeline → view 5 CO results

Each page has:
- **Email Simulator** — send plain/HTML/image/burst emails to the local SMTP server
- **Pipeline Visualizer** — animated flow showing active processing step
- **Run All COs** button — executes the full pipeline and renders results
- **CO Result Cards** — expandable cards with formula, metrics, and plots

### UI Architecture (4 layers)

```
pages/          ← thin orchestrators (~40 lines each), no logic
  └── runners/  ← math_pipeline_runner.py
        └── sections/   ← math_results.py (read session_state)
              └── components/  ← co_result_card, charts, simulator_ui, etc.
```

---

## Sending Test Emails (CLI)

The SMTP server must be running before sending emails. It starts automatically when the dashboard is open, or start it manually:

```bash
uv run python -m simulator.smtp_server
```

Then in a separate terminal:

```bash
# Send 5 spam emails
uv run send-emails --type plain_spam --count 5

# Send an HTML spam email
uv run send-emails --type html_spam --count 3

# Send an image spam email (generates synthetic noisy PNG)
uv run send-emails --type image_spam

# Send a burst of 50 emails (triggers Laplace burst detection)
uv run send-emails --type burst_spam --count 50 --delay 0.02

# Send 1000 mixed emails (for parallel benchmark)
uv run send-emails --type batch_1000
```

Available email types: `plain_spam`, `plain_ham`, `html_spam`, `image_spam`, `burst_spam`, `batch_1000`

---

## Project Structure

```
email-spam-detection/
├── config/
│   ├── settings.py          # Central config — paths, SMTP, compute backend
│   └── datasets.yaml        # 5 dataset registry entries
├── datasets/
│   └── downloader.py        # Auto-download + normalize to parquet
├── simulator/
│   ├── smtp_server.py       # aiosmtpd on localhost:1025 + asyncio.Queue
│   ├── email_builder.py     # 6 email types + synthetic image generator
│   ├── send_emails.py       # CLI send script (main() entry point)
│   └── templates/           # spam_texts.py + ham_texts.py
├── pipeline/
│   ├── preprocessor.py      # MIME decode, HTML strip, tokenize, route images
│   ├── feature_extractor.py # TF-IDF (10k features, bigrams) + pytesseract OCR
│   └── classifier.py        # Final aggregator: 0.8×LS_score + 0.2×burst_flag
├── math_module/
│   ├── co1_pde_image.py     # Heat equation ∂u/∂t = α∇²u, per-channel RGB
│   ├── co2_linear_transform.py  # Random projection T: R^d → R^100
│   ├── co3_pca.py           # PCA from scratch, gram matrix trick for d>N
│   ├── co4_laplace.py       # Numerical Laplace F(s) + ArrivalTracker singleton
│   └── co5_least_squares.py # w = (XᵀX + λI)⁻¹Xᵀy via np.linalg.solve
├── dashboard/
│   ├── app.py               # Streamlit entry point + home page
│   ├── data_loader.py       # Demo (synthetic) + real (dataset) data loading
│   ├── math_pipeline_runner.py  # Runs all 5 Math COs, stores in session_state
│   ├── pages/
│   │   ├── 1_math_subject.py    # Math page orchestrator (~40 lines)
│   ├── sections/
│   │   ├── math_results.py      # Reads session_state, renders Math CO cards
│   ├── components/
│   │   ├── page_header.py       # Theme loader + gradient header
│   │   ├── charts.py            # Reusable chart wrappers
│   │   ├── co_result_card.py    # Expandable CO result card with formula block
│   │   ├── email_simulator_ui.py  # Simulator controls + live feed
│   │   └── pipeline_visualizer.py # Animated pipeline flow HTML
│   └── styles/
│       └── theme.css            # Dark theme — teal #00d4aa + purple #7c3aed
├── data/
│   ├── raw/                 # Downloaded raw datasets (gitignored)
│   ├── processed/           # Normalized parquet files (gitignored)
│   └── synthetic/           # Generated image attachments (gitignored)
├── .env.example
├── pyproject.toml           # hatchling build-system + all dependencies
└── MASTER_PLAN.md
```

---

## Compute Backend

The system auto-detects a compute backend at import time in `config/settings.py`:

| Platform | Backend | Method |
|----------|---------|--------|
| Windows/Linux | `numba` | CPU parallel JIT when available |
| macOS (Apple Silicon) | `numpy` | Vectorized BLAS operations |

---

## Math Pipeline — Data Flow

```
Demo/Real Data (X: N×500, y: N)
    │
    ▼ CO2: Linear Projection
    T: R^500 → R^100  (random projection matrix, normalized rows)
    │
    ▼ CO3: PCA
    R^100 → R^50  (gram matrix trick, eigendecomposition)
    │
    ├──▶ CO5: Least Squares Classifier
    │    w = (XᵀX + λI)⁻¹Xᵀy  (λ=1e-4 ridge regularization)
    │    threshold = 0.5
    │
    └──▶ CO4: Laplace Transform (independent — simulated burst)
         F(s) = Σ f(tₙ)·e^(-s·tₙ)·Δt  over s ∈ [0.01, 10.0]
         burst_detected if peak_rate ≥ 5.0 emails/sec

CO1: PDE Denoising (independent — runs on synthetic image)
     ∂u/∂t = α∇²u  (α=0.1, dt=0.25, 15 iterations)
```

---

## Final Classification Logic

`pipeline/classifier.py` — `SpamClassifier`:

```
spam_probability = clip(0.8 × ls_score + 0.2 × burst_flag, 0, 1)
label = "spam" if spam_probability ≥ 0.5 else "ham"
confidence = |spam_probability - 0.5| × 2   # 0=uncertain, 1=certain
```

Weights are configurable: `SpamClassifier(ls_weight=0.8, burst_weight=0.2, threshold=0.5)`

---

## Subject Mapping

### Mathematics COs

| CO | Concept | Formula | Application |
|----|---------|---------|-------------|
| CO1 | PDE — Heat Equation | `∂u/∂t = α∇²u` | Denoise image spam attachments |
| CO2 | Linear Transformation | `v' = Tv, T ∈ R^(m×n)` | Project TF-IDF vectors R^500 → R^100 |
| CO3 | PCA via Eigendecomposition | `C = VΛVᵀ, Z = X̄Vₖ` | Reduce features R^100 → R^50 |
| CO4 | Laplace Transform | `F(s) = ∫f(t)e^(-st)dt` | Detect email burst attacks |
| CO5 | Least Squares | `w = (XᵀX + λI)⁻¹Xᵀy` | Train spam/ham linear classifier |

---

## Development

```bash
# Run tests
uv run pytest

# Check config and compute backend
uv run python -c "from config.settings import print_config; print_config()"

# Verify compute backend
uv run python -c "from config.settings import COMPUTE_BACKEND; print(COMPUTE_BACKEND)"

# Start SMTP server standalone
uv run python -m simulator.smtp_server

# Run a single CO module directly
uv run python -c "from math_module.co5_least_squares import run; import numpy as np; r = run(np.random.randn(100,50).astype('f'), np.random.randint(0,2,100)); print(r.accuracy)"
```

---

## Dependencies

Built with `hatchling` build backend. Key packages:

| Group | Packages |
|-------|---------|
| Math/ML | numpy, scipy, scikit-learn, pandas |
| Visualization | matplotlib, plotly, altair |
| Dashboard | streamlit, streamlit-extras |
| Image | opencv-python, Pillow, pytesseract |
| Email | aiosmtpd (server), smtplib (stdlib, sender) |
| Parallel | numba (optional, platform-dependent) |
| Config | pyyaml, python-dotenv, rich |
| Dev | pytest, pytest-asyncio |
