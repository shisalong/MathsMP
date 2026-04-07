# Task Tracker — Email Spam Detection System
> Update this file as each task is completed.
> Format: [x] = done, [-] = in progress, [ ] = pending

---

## Phase 0 — Project Scaffold
- [x] 0.1 UV init — `uv init email-spam-detection`
- [x] 0.2 pyproject.toml — all dependencies configured
- [x] 0.3 Directory structure — all folders + __init__.py files created
- [x] 0.4 .env.example — environment variable template
- [x] 0.5 .gitignore — updated with data/, __pycache__, .env

## Phase 1 — Configuration & Dataset Layer
- [x] 1.1 config/settings.py — central config + GPU backend detector
- [x] 1.2 config/datasets.yaml — 5 dataset registry entries
- [x] 1.3 datasets/downloader.py — auto-download + normalize to common schema

## Phase 2 — Email Simulator
- [x] 2.1 simulator/smtp_server.py — aiosmtpd on localhost:1025 + asyncio.Queue
- [x] 2.2 simulator/email_builder.py — 6 email types + synthetic image generator
- [x] 2.3 simulator/send_emails.py — CLI send script (--type, --count, --delay)
- [x] 2.4 simulator/templates/spam_texts.py — spam text templates
- [x] 2.5 simulator/templates/ham_texts.py — ham text templates

## Phase 3 — Core Pipeline
- [x] 3.1 pipeline/preprocessor.py — MIME decode, HTML strip, tokenize, route images
- [x] 3.2 pipeline/feature_extractor.py — TF-IDF vectorizer + pytesseract OCR
- [x] 3.3 pipeline/classifier.py — final spam/ham aggregator

## Phase 4 — Math Module
- [x] 4.1 math_module/co1_pde_image.py — heat equation PDE denoising
- [x] 4.2 math_module/co2_linear_transform.py — linear map on feature vectors
- [x] 4.3 math_module/co3_pca.py — PCA via covariance + eigendecomposition
- [x] 4.4 math_module/co4_laplace.py — Laplace transform on arrival signal
- [x] 4.5 math_module/co5_least_squares.py — least squares classifier

## Phase 5 — Removed
The project now focuses on Maths subject only.

## Phase 6 — Dashboard
- [x] 6.1 dashboard/app.py — streamlit entry point + page router
- [x] 6.2 dashboard/styles/theme.css — dark modern theme
- [x] 6.3 dashboard/components/email_simulator_ui.py — send controls + live feed
- [x] 6.4 dashboard/components/pipeline_visualizer.py — animated flow diagram
- [x] 6.5 dashboard/components/co_result_card.py — expandable CO result card
- [x] 6.6 dashboard/components/charts.py — reusable chart wrappers
- [x] 6.7 dashboard/pages/1_math_subject.py — Math CO workflow page

## Phase 7 — Integration & Docs
- [ ] 7.1 End-to-end integration test — run `uv sync` then `streamlit run dashboard/app.py`
- [x] 7.2 README.md — full setup + usage guide

---

## Notes & Decisions Log
| Date | Decision | Reason |
|------|----------|--------|
| - | No CUDA — use numba CPU parallel (Win) / numpy (M4) | Neither machine has CUDA GPU |
| - | SMS Spam as default dataset | Smallest (500KB), fastest for dev/demo |
| - | aiosmtpd for local SMTP | No real email server needed |
| - | Synthetic images via Pillow | No external image spam dataset needed |
| - | All paths via pathlib | Cross-platform Windows + macOS |
| - | streamlit session_state for email queue | Shared state between pages |
| - | Non-monolithic UI — pages are thin orchestrators | Maintainability + separation of concerns |
| - | Demo data by default (no download needed) | Faster dev/demo startup |
