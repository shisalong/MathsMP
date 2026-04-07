# Email Spam Detection System — Master Plan
> This document is the single source of truth for the entire project.
> Reference this before every task to maintain context.

---

## Project Identity

- **Name:** email-spam-detection
- **Type:** UV Python Project
- **Python:** >=3.11 (pinned 3.11)
- **UV Version:** 0.7.20
- **Purpose:** College project demonstrating Email Spam Detection mapped to two subjects:
  - Subject 1: Mathematics (PDEs, Linear Algebra, Laplace, Least Squares)

---

## System Profile

| Property | Windows (Dev) | macOS M4 (Demo) |
|----------|--------------|-----------------|
| OS | Windows 11 Enterprise | macOS (Apple Silicon M4) |
| CPU | Intel i7-1265U (10 cores, 12 threads) | Apple M4 |
| RAM | 32 GB | TBD |
| GPU | Intel Iris Xe (no CUDA) | Apple Metal (no CUDA) |
| Python | 3.11.4 | 3.11+ |
| UV | 0.7.20 | latest |

### GPU Strategy (Critical)
- No CUDA on either machine
- Windows Intel Xe → use `numba @njit(parallel=True)` CPU parallel JIT
- macOS M4 → use `numpy` vectorized batch operations (Metal not directly accessible from Python without heavy deps)
- Runtime detector in `config/settings.py` picks backend automatically:
  ```python
  import platform, sys
  if platform.system() == "Darwin":  # macOS M4
      COMPUTE_BACKEND = "numpy"
  else:  # Windows with numba
      COMPUTE_BACKEND = "numba"
  ```
- Both paths produce identical results, only performance differs
- Parallel compute shows speedup comparison: parallel vs sequential

---

## Subject Mapping

### Subject 1: Mathematics

| CO | Topic | Application in Spam Detection |
|----|-------|-------------------------------|
| CO1 | Partial Differential Equations | Heat equation PDE denoising on image spam attachments |
| CO2 | Linear Transformations | Apply linear map T to TF-IDF feature vectors for space transformation |
| CO3 | Orthonormal Bases & Inner Products | PCA via covariance + eigendecomposition to reduce 10,000 → 50 dims |
| CO4 | Laplace Transform | Model email arrival rate as signal f(t), detect spam bursts in frequency domain |
| CO5 | Least Squares | Train classifier: w = (XᵀX)⁻¹Xᵀy, predict spam/ham |

---

## Tech Stack

### Core
- `python 3.11+`
- `uv` — package and project manager
- `numpy` — matrix operations, linear algebra
- `scipy` — Laplace transform, least squares
- `scikit-learn` — TF-IDF, PCA reference, metrics
- `pandas` — dataset handling

### Math Module
- `numpy` — PDE iteration, linear transforms, PCA
- `scipy.signal` — Laplace transform numerical computation
- `matplotlib` — all math visualizations
- `opencv-python` — image array operations for PDE
- `pytesseract` — OCR on denoised images
- `Pillow` — synthetic image generation

### Email Simulator
- `aiosmtpd` — local SMTP server on localhost:1025
- `smtplib` — send emails programmatically
- `imaplib` — receive/read emails
- `email` (stdlib) — construct MIME email objects
- `asyncio` — async email queue

### Dashboard
- `streamlit` — main UI framework
- `plotly` — interactive charts
- `matplotlib` — static math plots embedded in streamlit
- `streamlit-extras` — UI enhancements
- `altair` — timeline/signal charts

### Dev & Data
- `rich` — progress bars, tables in terminal
- `requests` — dataset downloads
- `pyyaml` — dataset config parsing
- `python-dotenv` — environment config
- `pytest` — testing

---

## Dataset Registry

| Dataset | Type | Size | Labels | Source |
|---------|------|------|--------|--------|
| Enron Email | Text emails | ~500MB | spam/ham | Kaggle CSV |
| SpamAssassin | Text emails | ~30MB | spam/ham | Apache public |
| SMS Spam Collection | SMS text | ~500KB | spam/ham | UCI ML Repo |
| Ling-Spam | Text emails | ~10MB | spam/ham | Direct download |
| TREC 2007 Public Corpus | Text emails | ~250MB | spam/ham | TREC public |

- All datasets normalized to schema: `{id, text, label, source}`
- Active dataset controlled by `config/datasets.yaml` → `active_dataset: sms_spam` (default, smallest for fast dev)
- Switch datasets without code change

---

## Email Types for Simulation

| Type | Content | Triggers |
|------|---------|---------|
| `plain_spam` | "Win a lottery! Click here!" text | Math CO5 classifier |
| `plain_ham` | Normal conversation text | Math CO5 baseline |
| `image_spam` | PIL-generated PNG with spam text + noise | Math CO1 PDE denoising |
| `html_spam` | HTML email with hidden links | Math CO2 linear transform |
| `burst_spam` | 50-100 emails in 2 seconds | Math CO4 Laplace burst detection |
| `batch_1000` | 1000 emails from dataset | (not used in the Math pipeline) |

### Synthetic Image Generation
- Use `Pillow` to render spam text onto colored background
- Add salt-and-pepper noise (random pixel corruption)
- Add Gaussian blur layer
- Save as PNG to `data/synthetic/`
- Purpose: gives PDE denoising (CO1-Math) something meaningful to work on

---

## Project Directory Structure

```
email-spam-detection/
│
├── pyproject.toml               # UV project config + all dependencies
├── .python-version              # pinned to 3.11
├── .env.example                 # environment variable template
├── README.md                    # setup + usage guide
├── MASTER_PLAN.md               # THIS FILE — full project documentation
├── TASK_TRACKER.md              # task-by-task progress tracker
│
├── config/
│   ├── __init__.py
│   ├── settings.py              # central config, GPU backend detector, all paths
│   └── datasets.yaml            # dataset registry with URLs, formats, configs
│
├── data/
│   ├── raw/                     # downloaded datasets land here (gitignored)
│   ├── processed/               # cleaned, tokenized, vectorized cache
│   └── synthetic/               # generated image spam attachments
│
├── simulator/
│   ├── __init__.py
│   ├── smtp_server.py           # aiosmtpd local SMTP server on port 1025
│   ├── send_emails.py           # CLI + callable: send any email type
│   ├── email_builder.py         # constructs all 6 email types
│   └── templates/
│       ├── spam_texts.py        # spam text templates list
│       └── ham_texts.py         # ham text templates list
│
├── pipeline/
│   ├── __init__.py
│   ├── preprocessor.py          # strip HTML, decode MIME, tokenize
│   ├── feature_extractor.py     # TF-IDF vectorizer, image OCR pipeline
│   └── classifier.py            # final spam/ham decision aggregator
│
├── math_module/
│   ├── __init__.py
│   ├── co1_pde_image.py         # CO1: heat equation PDE on image attachments
│   ├── co2_linear_transform.py  # CO2: linear transformation on feature vectors
│   ├── co3_pca.py               # CO3: PCA via covariance + eigendecomposition
│   ├── co4_laplace.py           # CO4: Laplace transform on arrival time signal
│   └── co5_least_squares.py     # CO5: least squares classifier w=(XᵀX)⁻¹Xᵀy
│
├── datasets/
│   ├── __init__.py
│   └── downloader.py            # auto-download, extract, normalize all datasets
│
└── dashboard/
    ├── app.py                   # streamlit entry point + page router
    ├── pages/
    │   ├── 1_math_subject.py    # Math CO workflow page
    ├── components/
    │   ├── __init__.py
    │   ├── email_simulator_ui.py  # send controls + live email feed table
    │   ├── pipeline_visualizer.py # animated step-by-step flow diagram
    │   ├── co_result_card.py      # expandable CO result card component
    │   └── charts.py              # reusable plotly/matplotlib chart wrappers
    └── styles/
        └── theme.css              # custom dark theme CSS
```

---

## Dashboard Design

### Theme
- Background: `#0e1117` (dark)
- Primary accent: `#00d4aa` (teal)
- Secondary accent: `#7c3aed` (purple)
- Card background: `#1a1f2e`
- Border: `#2d3748`
- Font: Inter (Google Fonts)
- Monospace: JetBrains Mono (for traces/tables)

### Page 1: Mathematics Subject
```
┌─────────────────────────────────────────────────────────┐
│  🧮 MATHEMATICS — Email Spam Detection                  │
├──────────────────┬──────────────────────────────────────┤
│  Email Simulator │  Pipeline Flow Visualizer            │
│  [Send Spam]     │  CO1→CO2→CO3→CO5 animated steps      │
│  [Send Ham]      │  (each step highlights as active)    │
│  [Send Image]    │                                      │
│  [Send Burst]    │                                      │
│  Live email feed │                                      │
├──────────────────┴──────────────────────────────────────┤
│  CO Result Cards (expandable, 5 cards)                  │
│  ┌─CO1: PDE──┐ ┌─CO2: LinT─┐ ┌─CO3: PCA──┐           │
│  │ formula   │ │ formula   │ │ formula   │           │
│  │ plot      │ │ plot      │ │ plot      │           │
│  │ result    │ │ result    │ │ result    │           │
│  └───────────┘ └───────────┘ └───────────┘           │
│  ┌─CO4: Laplace──────┐ ┌─CO5: LeastSquares──┐        │
│  │ time/freq plots   │ │ decision boundary  │        │
│  │ burst alert       │ │ confusion matrix   │        │
│  └───────────────────┘ └────────────────────┘        │
└─────────────────────────────────────────────────────────┘
```

---

## Data Flow — End to End

```
[Email Simulator]
      │
      │ smtplib.sendmail() → localhost:1025
      ▼
[SMTP Server - aiosmtpd]
      │
      │ stores in asyncio.Queue
      ▼
[Pipeline: Preprocessor]     ← strip HTML, tokenize, extract attachments
      │
      ├──[has image?]──────→ [Math CO1: PDE Denoising] → OCR text
      │
      ▼
[Pipeline: Feature Extractor] ← TF-IDF → 10,000-dim vector
      │
      ▼
[Math CO2: Linear Transform]  ← apply transformation matrix T
      │
      ▼
[Math CO3: PCA]               ← reduce 10,000 → 50 dims
      │
      ▼
[Math CO5: Least Squares]     ← classify spam/ham
      │
      ├──────────────────────→ [Math CO4: Laplace]  ← parallel: track arrival signal
      │
      ▼
[Dashboard: Result Display]   ← show all CO outputs, plots, verdicts
```

---

## Build Phases & Task Order

### Phase 0 — Project Scaffold
- [x] 0.1 UV init — `uv init email-spam-detection`
- [x] 0.2 pyproject.toml — hatchling build-system + all dependencies
- [x] 0.3 Directory structure + __init__.py files
- [x] 0.4 .env.example
- [x] 0.5 .gitignore update

### Phase 1 — Configuration & Dataset Layer
- [x] 1.1 config/settings.py — central config + GPU backend detector
- [x] 1.2 config/datasets.yaml — dataset registry
- [x] 1.3 datasets/downloader.py — auto-download + normalize

### Phase 2 — Email Simulator
- [x] 2.1 simulator/smtp_server.py — aiosmtpd local server
- [x] 2.2 simulator/email_builder.py — build all 6 email types + synthetic images
- [x] 2.3 simulator/send_emails.py — CLI send script with main() entry point
- [x] 2.4 simulator/templates/ — spam/ham text templates

### Phase 3 — Core Pipeline
- [x] 3.1 pipeline/preprocessor.py — MIME decode, tokenize, route
- [x] 3.2 pipeline/feature_extractor.py — TF-IDF + OCR
- [x] 3.3 pipeline/classifier.py — final aggregator (0.8×LS + 0.2×burst)

### Phase 4 — Math Module
- [x] 4.1 math_module/co1_pde_image.py — heat equation, per-channel RGB, 15 iters
- [x] 4.2 math_module/co2_linear_transform.py — random projection R^d → R^100
- [x] 4.3 math_module/co3_pca.py — gram matrix trick for d>N
- [x] 4.4 math_module/co4_laplace.py — numerical F(s) + ArrivalTracker singleton
- [x] 4.5 math_module/co5_least_squares.py — ridge regularization via np.linalg.solve

### Phase 6 — Dashboard
- [x] 6.1 dashboard/app.py — entry point + home page
- [x] 6.2 dashboard/styles/theme.css — dark modern theme
- [x] 6.3 dashboard/components/email_simulator_ui.py
- [x] 6.4 dashboard/components/pipeline_visualizer.py
- [x] 6.5 dashboard/components/co_result_card.py
- [x] 6.6 dashboard/components/charts.py
- [x] 6.7 dashboard/pages/1_math_subject.py — thin orchestrator
- [x] 6.9 dashboard/sections/math_results.py — CO result rendering
- [x] 6.11 dashboard/math_pipeline_runner.py — session_state runner
- [x] 6.13 dashboard/data_loader.py — demo + real data

### Phase 7 — Integration & Docs
- [ ] 7.1 End-to-end integration test
- [x] 7.2 README.md — full setup + usage guide with all technical details

---

## Key Decisions & Constraints

1. **No CUDA anywhere** — numba CPU parallel on Windows, numpy vectorized on M4
2. **One shared dataset** flows through both subjects — no duplication
3. **Synthetic images** generated by Pillow — no external image spam needed
4. **aiosmtpd** for local SMTP — no real email server needed
5. **SMS Spam Collection** as default dataset — smallest (500KB), fast for dev/demo
6. **All paths via pathlib** — cross-platform Windows + macOS
7. **streamlit session_state** for shared email queue between pages
8. **Each CO module is independently callable** — can demo one CO without running full pipeline
9. **Rich terminal output** for all non-dashboard runs — professional CLI experience
10. **pytesseract** requires Tesseract binary installed separately — documented in README
11. **Non-monolithic UI** — pages are thin orchestrators; logic split into runners, sections, components
12. **numba warmup** — CO5 runs a 2-sample warmup compile before timing to get true parallel performance
13. **Demo data shape** — `(n_samples, 500)` float32, 60/40 ham/spam split, seeded for reproducibility
14. **Classifier weights** — `SpamClassifier(ls_weight=0.8, burst_weight=0.2, threshold=0.5)` — tunable
15. **Math pipeline chain** — CO2 (R^500→R^100) → CO3 (R^100→R^50) → CO5 (classify); CO1 and CO4 are independent
16. **ArrivalTracker singleton** — `get_tracker()` in co4_laplace.py tracks real email arrivals; dashboard uses `simulate_burst=True` for demo
17. **hatchling build-system** — required for `uv sync` to install entry points; packages list in `tool.hatch.build.targets.wheel`
18. **dashboard/ has no __init__.py** — intentional; Streamlit's multi-page routing requires pages/ to be a plain directory

---

## Running the App

```bash
# Install dependencies
uv sync

# Download datasets
uv run python -m datasets.downloader

# Start dashboard
uv run streamlit run dashboard/app.py

# Send test emails (while dashboard is running)
uv run python -m simulator.send_emails --type plain_spam --count 5
uv run python -m simulator.send_emails --type burst_spam --count 50
uv run python -m simulator.send_emails --type image_spam --count 3
```

---

## Dependencies (pyproject.toml groups)

```toml
[project]
dependencies = [
    "numpy>=1.26",
    "scipy>=1.11",
    "scikit-learn>=1.3",
    "pandas>=2.1",
    "matplotlib>=3.8",
    "plotly>=5.17",
    "streamlit>=1.28",
    "streamlit-extras>=0.3",
    "opencv-python>=4.8",
    "Pillow>=10.0",
    "pytesseract>=0.3.10",
    "aiosmtpd>=1.4",
    "requests>=2.31",
    "pyyaml>=6.0",
    "python-dotenv>=1.0",
    "rich>=13.6",
    "altair>=5.1",
]

[dependency-groups]
dev = [
    "pytest>=7.4",
    "pytest-asyncio>=0.21",
]
```
