# User Guide — Email Spam Detection System

This guide teaches you how to install, start, and use the Email Spam Detection dashboard from scratch. No prior knowledge of the codebase is needed.

---

## Table of Contents

1. [What This App Does](#1-what-this-app-does)
2. [Before You Start — Installation](#2-before-you-start--installation)
   - [Windows Setup](#windows-setup)
   - [macOS Apple Silicon Setup (M4 / M5)](#macos-apple-silicon-setup-m4--m5)
3. [Datasets — Download & Switch](#3-datasets--download--switch)
4. [Starting the Dashboard](#4-starting-the-dashboard)
5. [Home Page](#5-home-page)
6. [Mathematics Subject Page](#6-mathematics-subject-page)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. What This App Does

This is a **mathematics-focused college demonstration app**. It shows how email spam detection can be explained through mathematical ideas:

| Topic | What it demonstrates |
|-------|----------------------|
| **Mathematics** | PDEs, Linear Algebra, PCA, Laplace Transform, Least Squares |

### What you will see

- A **home page** with an overview
- A **Math Subject page** with 5 expandable result cards, each showing a mathematical concept applied to spam detection
- An **Email Simulator** on each page to send test emails (plain, HTML, image, burst)
- **Live plots and metrics** generated after running the pipeline

---

## 2. Before You Start — Installation

### Requirements

| Item | Minimum version | Check command |
|------|----------------|---------------|
| Python | 3.11 | `python --version` |
| uv | 0.7 | `uv --version` |
| Git | any | `git --version` |

> **uv** is the package manager used by this project. Install it from [https://docs.astral.sh/uv/](https://docs.astral.sh/uv/) if you don't have it.

---

### Windows Setup

#### Step 1 — Install uv

Open PowerShell and run:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Verify: `uv --version`

#### Step 2 — Get the code

```bash
git clone <repo-url>
cd email-spam-detection
```

#### Step 3 — Install all dependencies

```bash
uv sync
```

Expected output (last few lines):

```
Installed 67 packages in 5.76s
 + streamlit==1.55.0
 + numpy==2.4.4
 + numba==0.64.0
 ...
```

#### Step 4 — Create your environment file

```bash
copy .env.example .env
```

#### Step 5 — Verify

```bash
uv run python -c "from config.settings import print_config; print_config()"
```

Expected: `Compute Backend: numba`

---

### macOS Apple Silicon Setup (M4 / M5)

You already have Python 3.11 installed. Follow these steps.

#### Step 1 — Install Homebrew (if not already installed)

Open Terminal and run:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

After install, the terminal will print two commands to add Homebrew to your PATH. Run them. They look like:

```bash
(echo; echo 'eval "$(/opt/homebrew/bin/brew shellenv)"') >> ~/.zprofile
eval "$(/opt/homebrew/bin/brew shellenv)"
```

Verify: `brew --version`

#### Step 2 — Install uv

```bash
brew install uv
```

Verify: `uv --version`

#### Step 3 — Get the code

```bash
git clone <repo-url>
cd email-spam-detection
```

#### Step 4 — Install all dependencies

```bash
uv sync
```

What happens on macOS Apple Silicon:
- Uses your existing Python 3.11
- Installs all packages with native **arm64** wheels
- **Skips `numba`** automatically — not needed, numpy is used instead
- Installs `opencv-python-headless` — avoids GUI display issues on macOS

Expected output (last few lines):

```
Installed 66 packages in 8.12s
 + streamlit==1.55.0
 + numpy==2.4.4
 + scipy==1.17.1
 ...
```

> Note: numba will NOT appear in the list — this is correct and expected on macOS.

#### Step 5 — Create your environment file

```bash
cp .env.example .env
```

No changes needed. Defaults work on macOS.

#### Step 6 — (Optional) Install Tesseract OCR

Only needed for image spam OCR. Skip if not required.

```bash
brew install tesseract
which tesseract
# Prints something like: /opt/homebrew/bin/tesseract
```

Then add to `.env`:
```
TESSERACT_PATH=/opt/homebrew/bin/tesseract
```

> On Apple Silicon, Homebrew installs to `/opt/homebrew/bin/` not `/usr/local/bin/`. Always use `which tesseract` to get the exact path.

#### Step 7 — Verify

```bash
uv run python -c "from config.settings import print_config; print_config()"
```

Expected output on macOS:

```
         Spam Detection Config
┌──────────────────┬──────────────────┐
│ Platform         │ Darwin           │
│ Compute Backend  │ numpy            │  ← must say numpy, not numba
│ Active Dataset   │ sms_spam         │
│ SMTP             │ localhost:1025   │
└──────────────────┴──────────────────┘
```

If you see `numpy` as the backend, you are ready.

#### Step 8 — Start the dashboard

```bash
uv run streamlit run dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501) in Safari or Chrome.

#### What is different on macOS vs Windows

| Feature | Windows | macOS M4 / M5 |
|---------|---------|---------------|
| Compute backend | `numba` | `numpy` |
| numba installed | Yes | No (skipped automatically) |
| opencv package | `opencv-python` | `opencv-python-headless` |
| Tesseract path | `C:\Program Files\Tesseract-OCR\tesseract.exe` | `/opt/homebrew/bin/tesseract` |
| Results identical | ✅ Yes | ✅ Yes |

> The numpy vectorized path on Apple Silicon uses Apple’s Accelerate BLAS framework under the hood, which is highly optimised for M-series chips.


---

## 3. Datasets — Download & Switch

The Math page has two data modes:

- **Demo data ✅ (default)** — synthetic random data generated in memory. No download needed. Works offline.
- **Real data ☐ (uncheck "Demo data")** — uses a real spam dataset downloaded to `data/processed/`. Must be downloaded **before** unchecking.

### Available datasets

| Key | Name | Size | Emails | Auto-download? |
|-----|------|------|--------|----------------|
| `sms_spam` | SMS Spam Collection | 0.5 MB | 5,574 | ✅ Yes |
| `spam_assassin` | SpamAssassin Public Corpus | 30 MB | ~6,000 | ✅ Yes |
| `ling_spam` | Ling-Spam Dataset | 10 MB | ~2,893 | ❌ Manual (Kaggle) |
| `trec_2007` | TREC 2007 Public Corpus | 250 MB | ~75,000 | ❌ Manual (form) |
| `enron` | Enron Email Dataset | 500 MB | ~33,000 | ❌ Manual (Kaggle) |

### How to download

**Auto-download datasets** (`sms_spam`, `spam_assassin`):

```bash
# Download the default dataset (whatever ACTIVE_DATASET is set to in .env)
uv run download-data

# Or specify a dataset explicitly
uv run download-data --dataset sms_spam
uv run download-data --dataset spam_assassin
```

The downloaded data is saved to `data/processed/<dataset_key>.parquet`.

**Manual-download datasets** (`ling_spam`, `trec_2007`, `enron`):

These require downloading from external sources (Kaggle account or form submission). The `.env` file contains step-by-step instructions for each one — open `.env` and search for the dataset name.

### How to switch datasets

1. Open `.env` in a text editor
2. Change the `ACTIVE_DATASET` line:
   ```
   ACTIVE_DATASET=spam_assassin
   ```
3. Download the dataset if not already downloaded:
   ```bash
   uv run download-data --dataset spam_assassin
   ```
4. Restart the dashboard
5. On the Math page, **uncheck "Demo data"** and click **▶ Run All COs**

### What happens if the dataset is not downloaded

If you uncheck "Demo data" without downloading first, you will see a red error:

> Dataset not found. Run: uv run python -m datasets.downloader

The **▶ Run All COs** button will not run. Download the dataset first, then try again.

### Demo data vs Real data

| | Demo data ✅ | Real data ☐ |
|---|---|---|
| Source | Random numbers generated in memory | Real spam/ham text, TF-IDF vectorized |
| Download needed | No | Yes — run `uv run download-data` first |
| Internet needed | No | Only for the one-time download |
| Sample count | Controlled by Samples slider (100–2000) | Controlled by Samples slider (up to dataset size) |
| Reproducible | Yes — seeded random generator | Yes — fixed random sample from dataset |
| Good for | Quick demo, testing COs work | Realistic results, meaningful accuracy |

> **Tip:** For a college demo presentation, demo data is sufficient — the COs produce valid plots and metrics regardless. Use real data only if you want to show realistic spam classification accuracy.

---

## 4. Starting the Dashboard

Open a terminal, navigate to the project folder, and run:

```bash
cd email-spam-detection
uv run streamlit run dashboard/app.py
```

The terminal will print:

```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Your browser opens automatically. If it does not, open [http://localhost:8501](http://localhost:8501) manually.

> **To stop the dashboard:** press `Ctrl + C` in the terminal.

### What runs in the background

When the dashboard starts, it automatically:
- Loads the theme and configuration
- Detects your compute backend (`numba` on Windows, `numpy` on macOS)

### SMTP Server (for Email Simulator only)

The Email Simulator on each page sends test emails to a local SMTP server. This server must be started **manually** in a separate terminal:

```bash
# Terminal 1 — SMTP server
uv run python -m simulator.smtp_server

# Terminal 2 — Dashboard
uv run streamlit run dashboard/app.py
```

The SMTP server is **only needed for the Email Simulator** (▶ Send button). The **▶ Run All COs** button works without it — it uses demo/dataset data directly.

If the SMTP server is not running, the simulator panel shows a yellow warning with instructions.

To stop the SMTP server: press `Ctrl + C` in its terminal.

---

## 5. Home Page

The first page you see is the **Home Page** at `http://localhost:8501`.

### Layout

```
┌─────────────────────────────────────────────────────────────┐
│  SIDEBAR                │  MAIN CONTENT                     │
│                         │                                   │
│  📧 Spam Detection      │  📧 Email Spam Detection System   │
│                         │  subtitle                         │
│  System Info            │  ─────────────────────────────    │
│  · Backend: numba       │  ┌──────────────┐ ┌───────────┐  │
│  · Dataset: sms_spam    │  │ 🧮 Math      │            │
│  · SMTP: localhost:1025 │  │ Subject      │ │ Subject   │  │
│                         │  │ CO1 ... CO5  │ │ CO1...CO5 │  │
│  Pages                  │  └──────────────┘ └───────────┘  │
│  🧮 Math Subject        │                                   │
│                         │  🚀 Quick Start                   │
│                         │  Step 1 | Step 2 | Step 3         │
└─────────────────────────────────────────────────────────────┘
```

### Sidebar

The sidebar is always visible on every page. It shows:

- **System Info** — the compute backend being used, active dataset, and SMTP address
- **Pages** — a description of what each subject page covers
- Navigation links to the Math page appear at the top of the sidebar automatically (Streamlit multi-page routing)

### Main content

- A **Math subject card** listing the 5 Course Outcomes (COs) it demonstrates.
- **Quick Start** — three info boxes reminding you of the 3-step flow:
  1. Select a subject page
  2. Use the Email Simulator to send test emails
  3. Click **▶ Run All COs** to see results

### How to navigate

Click either subject name in the **sidebar navigation** at the top of the sidebar to go to that page. You can also click the page links in the sidebar description area.

> The home page is read-only — there are no buttons to click here. It is purely an overview.


---

## 6. Mathematics Subject Page

Click **"1 math subject"** in the sidebar to open this page.

### Page Layout

```
┌─────────────────────────────────────────────────────────────┐
│  🧮 Mathematics Subject                                     │
│  subtitle                                                   │
│  ─────────────────────────────────────────────────────────  │
│  LEFT COLUMN (1/3)        │  RIGHT COLUMN (2/3)            │
│                           │                                 │
│  📨 Email Simulator       │  🔬 Math Pipeline Flow         │
│  [Type dropdown]          │  CO1→CO2→CO3→CO5→RESULT        │
│  [Count] [Delay]          │                                 │
│  [▶ Send] [🔄 Reset]      │  ── Run Full Math Pipeline ──  │
│                           │  [Samples slider]               │
│  📋 Live Email Feed       │  [Demo data checkbox]           │
│  (table of sent emails)   │  [▶ Run All COs button]        │
│                           │                                 │
│  ── Stats ──              │                                 │
│  Total | Spam | Ham | %   │                                 │
│  [donut chart]            │                                 │
│  ─────────────────────────────────────────────────────────  │
│  📊 CO Results (appear after running)                       │
│  [CO1 card] [CO2 card] [CO3 card] [CO5 card] [CO4 card]    │
└─────────────────────────────────────────────────────────────┘
```

---

### 6.1 Email Simulator (Left Column)

The Email Simulator sends test emails to the local SMTP server. This populates the live feed and provides arrival data for the Laplace Transform (CO4).

#### Controls

| Control | What it does |
|---------|-------------|
| **Email Type** dropdown | Choose what kind of email to send |
| **Count** number input | How many emails to send (1–1000) |
| **Delay (s)** number input | Seconds to wait between each email (0 = send all at once) |
| **▶ Send** button | Sends the emails in a background thread — UI stays responsive |
| **🔄 Reset** button | Clears the live feed and resets spam/ham counters |

#### Email Types

| Type | What it is | Best used for |
|------|-----------|---------------|
| `plain_spam` | Plain text spam email | Basic spam classification demo |
| `plain_ham` | Plain text normal email | Ham baseline |
| `html_spam` | HTML email with hidden links | CO2 linear transform demo |
| `image_spam` | Email with a noisy PNG attachment | CO1 PDE denoising demo |
| `burst_spam` | Many emails sent rapidly | CO4 Laplace burst detection |
| `batch_1000` | 1000 mixed emails | (not used in the Math pipeline) |

#### Recommended send sequence for Math demo

```
1. plain_spam   → Count: 5   → Delay: 0     → ▶ Send
2. plain_ham    → Count: 3   → Delay: 0     → ▶ Send
3. image_spam   → Count: 1   → Delay: 0     → ▶ Send
4. burst_spam   → Count: 50  → Delay: 0.02  → ▶ Send
```

After sending, the **Live Email Feed** table shows each email with its ID, type, verdict, and timestamp. The **Stats row** below it shows total count, spam count, ham count, spam rate percentage, and a donut chart.

---

### 6.2 Pipeline Flow Diagram (Right Column, Top)

The animated flow diagram shows the Math pipeline steps:

```
CO1          CO2              CO3          CO5             RESULT
PDE Denoise → Linear Transform → PCA Reduce → Least Squares → Spam/Ham
```

- Each box **highlights** (border glows, background tints) when that step is actively running
- CO4 (Laplace Transform) is not in the main chain — it runs independently on arrival timestamps
- A caption below the diagram explains this: *"CO4 (Laplace Transform) runs in parallel — monitors arrival timestamps continuously"*

---

### 6.3 Run Controls (Right Column, Bottom)

| Control | Default | What it does |
|---------|---------|-------------|
| **Samples** slider | 500 | Number of data samples to generate/load (100–2000) |
| **Demo data** checkbox | ✅ checked | Use synthetic data — no dataset download needed |
| **▶ Run All COs** button | — | Executes the full Math pipeline |

**Demo data** generates a `(n_samples, 500)` float32 feature matrix with a 60/40 ham/spam split. It is seeded for reproducibility — the same slider value always produces the same data.

**To use real data** instead: uncheck **Demo data**. This requires downloading the dataset first — see [Section 3: Datasets](#3-datasets--download--switch) for instructions.

The **Samples** slider controls exactly how many samples all COs process. For example, with 1000 samples:
- CO2 transforms all 1000 vectors
- CO3 runs PCA on all 1000 vectors
- CO5 trains on 800 and tests on 200 (80/20 split)
- CO1 and CO4 are independent of sample count

#### What happens when you click ▶ Run All COs

1. A spinner appears: *"Running Math pipeline..."*
2. The pipeline flow diagram highlights each step as it runs
3. A progress bar shows: `Processing: CO1: PDE Image Denoising (1/5)` → ... → `(5/5)`
4. After completion, the page reruns and **CO Results** appear below the divider
5. The pipeline flow diagram resets

The full run takes **5–15 seconds** depending on sample count.

---

### 6.4 CO Result Cards

After running, five expandable cards appear under **📊 CO Results**. Each card is collapsed by default — click the card header to expand it.

Every card contains:
- A **formula block** (teal left-border box) showing the mathematical formula
- A **description** caption explaining the concept
- A **metrics row** with key numbers
- A **Result** line summarising the outcome
- A **verdict badge** (green = Ham, red = Spam) where applicable
- A **plot** rendered from matplotlib

---

#### CO1 — PDE Image Denoising

**Formula:** `∂u/∂t = α∇²u  (Heat Equation)`

**What it shows:**
- The app takes the most recent synthetic image from `data/synthetic/` (generated when you sent `image_spam`)
- Applies the 2D heat equation iteratively — each iteration smooths noise by diffusing pixel values
- Runs for 15 iterations with α=0.1, dt=0.25

**Metrics shown:**
| Metric | Meaning |
|--------|---------|
| Iterations | Number of PDE steps applied (15) |
| Alpha (α) | Diffusion coefficient — higher = more smoothing |
| Final MSE | Mean squared change in last iteration — near 0 means converged |

**Plot — 3 panels:**
1. **Original (Noisy)** — the raw synthetic image with salt-and-pepper noise
2. **Denoised** — after 15 heat equation iterations
3. **PDE Convergence** — MSE per iteration, showing the curve dropping toward zero

> **What to explain:** The heat equation models how heat spreads through a material. Applied to an image, it spreads pixel intensity — smoothing out sharp noise spikes while preserving edges.

---

#### CO2 — Linear Transformation

**Formula:** `v' = Tv  (T: Rⁿ → Rᵐ, QR orthogonal)`

**What it shows:**
- Takes the feature matrix X (n_samples × 500)
- Builds a random projection matrix T via QR decomposition: `A = QR`, uses Q
- Applies: `v' = Tv` — projects each 500-dim vector to 100 dims
- QR ensures T is orthogonal: `QᵀQ = I` — norms are preserved

**Metrics shown:**
| Metric | Meaning |
|--------|---------|
| Input Dim | 500 (TF-IDF feature space) |
| Output Dim | 100 (projected space) |
| Matrix Shape | Shape of T (100 × 500) |

**Plot — 2 panels:**
1. **Before Transform** — scatter of first 2 TF-IDF dimensions (red = spam, blue = ham)
2. **After Transform** — scatter of first 2 projected dimensions

> **What to explain:** A linear transformation satisfies T(u+v) = T(u)+T(v) and T(cu) = cT(u). The QR decomposition gives us an orthogonal T — it rotates the feature space without stretching or compressing vectors.

---

#### CO3 — PCA Dimensionality Reduction

**Formula:** `C = (1/N)X̄ᵀX̄  →  Z = X̄Vₖ  (top-K eigenvectors)`

**What it shows:**
- Takes the 100-dim transformed vectors from CO2
- Centers the data: `X̄ = X - μ`
- Computes covariance matrix C and its eigendecomposition: `C = VΛVᵀ`
- Selects top 50 eigenvectors (principal components)
- Projects: `Z = X̄Vₖ` — reduces 100 dims to 50

**Metrics shown:**
| Metric | Meaning |
|--------|---------|
| Components | 50 principal components kept |
| Variance Kept | % of total variance retained in 50 PCs |
| PCs for 95% | How many PCs are needed to explain 95% of variance |

**Plot — 3 panels:**
1. **Explained Variance** — bar chart of variance per PC + cumulative line + red 95% threshold
2. **2D Projection** — scatter of PC1 vs PC2 (red = spam, blue = ham)
3. **3D Projection** — scatter of PC1, PC2, PC3

> **What to explain:** Principal components are orthonormal basis vectors — `⟨vᵢ, vⱼ⟩ = δᵢⱼ`. Projecting onto them gives the directions of maximum variance. The 2D/3D plots show whether spam and ham are separable in the reduced space.

---

#### CO5 — Least Squares Classifier

**Formula:** `w = (XᵀX + λI)⁻¹Xᵀy  →  ŷ = Xw`

**What it shows:**
- Takes the 50-dim PCA-reduced features from CO3
- Splits 80% train / 20% test
- Solves the normal equation with ridge regularization (λ=1e-4)
- Uses `np.linalg.solve` — more numerically stable than computing the inverse directly
- Predicts: `ŷ = Xw`, classifies as spam if `ŷ ≥ 0.5`

**Metrics shown:**
| Metric | Meaning |
|--------|---------|
| Accuracy | % of test emails correctly classified |
| Features | 50 (PCA output dimensions) |
| Samples | Number of test samples evaluated |

**Verdict badge:** Red SPAM if accuracy > 50%, green HAM otherwise (indicates whether the classifier is biased toward spam detection).

**Plot — 3 panels:**
1. **Prediction Score Distribution** — histogram of ŷ scores for spam (red) and ham (blue), with orange threshold line at 0.5
2. **Confusion Matrix** — 2×2 grid showing True/False Positives and Negatives
3. **Residuals (y - ŷ)** — scatter of prediction errors per sample

> **What to explain:** Least squares minimises `||Xw - y||²`. The closed-form solution avoids iterative gradient descent entirely. Ridge regularisation (λI) prevents overfitting when XᵀX is near-singular.

---

#### CO4 — Laplace Transform

**Formula:** `F(s) = ∫₀^∞ f(t)·e^(-st) dt  (burst detection)`

**What it shows:**
- Simulates a spam burst: 50 emails arriving in 2 seconds, then quiet
- Builds arrival rate signal f(t) — emails per second histogram
- Computes numerical Laplace transform: `F(s) ≈ Σ f(tₙ)·e^(-s·tₙ)·Δt` over s ∈ [0.01, 10.0]
- Detects burst if peak rate ≥ 5.0 emails/sec

**Metrics shown:**
| Metric | Meaning |
|--------|---------|
| Peak Rate | Maximum emails/sec observed |
| Burst Detected | ⚠️ YES if peak ≥ 5.0, ✓ NO otherwise |

**Verdict badge:** Red SPAM if burst detected, green HAM if normal traffic.

**Plot — 2 panels:**
1. **Time Domain f(t)** — bar chart of arrival rate over time. Orange dashed line = burst threshold. Red bars = burst detected.
2. **Frequency Domain F(s)** — the Laplace transform magnitude. A large spike at low s values indicates a burst.

**Alert text** at the bottom of the plot: either `⚠️ BURST DETECTED: X.X emails/sec` or `✓ Normal traffic: X.X emails/sec peak`.

> **What to explain:** The Laplace transform converts a time-domain signal into the frequency domain. A spam burst appears as a sharp spike in f(t) — and as a large F(s) value at low frequencies. This is how we detect coordinated spam campaigns.

---

### 6.5 Resetting and Re-running

- Click **🔄 Reset** in the Email Simulator to clear the feed and counters
- Change the **Samples** slider to a different value
- Click **▶ Run All COs** again — all 5 cards update with new results
- Results persist in the browser session until you reset or close the tab


---

## 7. Troubleshooting

### Dashboard does not open in browser

Open [http://localhost:8501](http://localhost:8501) manually. If the page does not load, check the terminal for errors.

---

### `uv sync` fails with Python version error

```
error: The Python request from `.python-version` resolved to Python 3.10.17,
which is incompatible with the project's Python requirement: `>=3.11`
```

Fix:
```bash
uv python pin 3.11
uv sync
```

---

### `▶ Run All COs` spinner runs forever

This usually means a module import failed silently. Check the terminal where you ran `streamlit run` — error tracebacks appear there, not in the browser.

Common cause: missing `.env` file.
```bash
cp .env.example .env
```

---

### CO1 PDE result shows a blank/grey image

The PDE module needs a synthetic image to work on. Send at least one `image_spam` email before running the pipeline:

```
Email Simulator → Type: image_spam → Count: 1 → ▶ Send
```

Then click **▶ Run All COs**.

---

### CO4 Laplace shows "Normal traffic" even after sending burst emails

The Laplace module uses a **simulated burst** by default (not real email timestamps). This is intentional — it guarantees a visible burst for demo purposes regardless of what you sent. The simulated burst always triggers the alert.

---

### Plots do not appear / show as broken images

This can happen if matplotlib tries to open a display window. The dashboard uses the `Agg` (non-interactive) backend automatically. If you see this error, restart the dashboard:

```bash
Ctrl + C
uv run streamlit run dashboard/app.py
```

---

### `send-emails` CLI command not found

The entry points are only registered after `uv sync` with the package installed. Run:

```bash
uv sync
uv run send-emails --type plain_spam --count 5
```

---

### numba JIT compile warning on first run

```
NumbaWarning: Compilation is falling back to object mode...
```

This is normal on the first run. numba compiles the parallel classifier to native code on first call. Subsequent runs are fast. The warning does not affect results.

---

### How to run tests

```bash
uv run pytest tests/ --ignore=tests/test_ui.py -q
```

Expected: `125 passed` in about 15 seconds.

---

### How to check which compute backend is active

```bash
uv run python -c "from config.settings import COMPUTE_BACKEND; print(COMPUTE_BACKEND)"
```

Returns `numba` on Windows or `numpy` on macOS.

---

### macOS — `brew: command not found` after Homebrew install

Add Homebrew to your shell PATH. On Apple Silicon:

```bash
echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
source ~/.zprofile
```

---

### macOS — `uv sync` fails or hangs

Try clearing the uv cache and retrying:

```bash
uv cache clean
uv sync
```

If a specific package fails, check if it has an arm64 wheel:

```bash
uv sync --verbose 2>&1 | grep -i "error\|failed\|arm64"
```

---

### macOS — Port 1025 permission denied

macOS restricts ports below 1024, but 1025 should be allowed. If you see a permission error:

```bash
# Check if something else is using port 1025
lsof -i :1025
```

If occupied, change `SMTP_PORT` in `.env` to `1026` or higher, then restart the dashboard.

---

### macOS — Tesseract not found at `/usr/local/bin/tesseract`

On Apple Silicon, Homebrew installs to `/opt/homebrew/bin/` not `/usr/local/bin/`:

```bash
which tesseract
# Copy the exact output path into TESSERACT_PATH in .env
```

---

## Quick Reference

### Start the app
```bash
uv run streamlit run dashboard/app.py
```

### Recommended demo sequence
```
Home page     → read overview (30 sec)
Math page     → send image_spam + burst_spam → Run All COs → expand all 5 cards (5 min)
```

### Email types cheat sheet
| Type | Triggers |
|------|---------|
| `plain_spam` | CO5 Least Squares classification |
| `plain_ham` | CO5 baseline |
| `html_spam` | CO2 Linear Transform (HTML links extracted) |
| `image_spam` | CO1 PDE Denoising (noisy PNG generated) |
| `burst_spam` | CO4 Laplace burst detection |
| `batch_1000` | (not used in the Math pipeline) |

### CO summary
| Page | CO | Concept | Key output |
|------|----|---------|-----------|
| Math | CO1 | Heat Equation PDE | Denoised image + convergence curve |
| Math | CO2 | Linear Transformation | Feature space scatter before/after |
| Math | CO3 | PCA | Explained variance + 2D/3D projection |
| Math | CO4 | Laplace Transform | Burst detection alert + F(s) plot |
| Math | CO5 | Least Squares | Accuracy + confusion matrix |
