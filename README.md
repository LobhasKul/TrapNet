<p align="left">
  <img src="docs/trapnet_logo.png" width="96" alt="TrapNet Logo" />
</p>

# TrapNet

> ***"Where Deception Weaves a Web, We Cast the Net."***

**Team:** `EduSmashers` | **Leader:** `Devashree Bhadalkar`  
**Track:** Innodata AI Hackathon — Track 2 (*Visual Problem & Model Evaluation / Visual Task Factory*)

**A Multimodal, Ground-Truth-Verifiable Benchmark and Detector for Coordinated Inauthentic Behavior, Fake Profiles, & Email Phishing**

TrapNet turns social media screenshots, public profile links, and suspicious emails into structured, ground-truth-verified forensic evidence by fusing **Vision & OCR**, **NLP & Stylometry**, **Zero-Telemetry Attribution & Location Clues**, and **Graph Neural Networks (GraphSAGE + Louvain)**.

---

## Key Capabilities & Innovations

- **Zero-Telemetry Attribution (`trapnet/image_forensics.py`)**: Even after social platforms strip EXIF/device metadata, TrapNet links fake rings using **Visual DNA (`AvatarEmbedNet` CNN + 64-bit `dHash`)**, **Language & Handle DNA (`Sentence-BERT` + homoglyph matcher)**, **Burst Timing & Regional Location Clues** (cities/countries, scripts, `+91/+1/+44` prefixes, `INR/UPI/HDFC/USD` payment rails, timestamps, raw EXIF GPS when intact), and **GraphSAGE Ring Reconstruction**.
- **Organized Cluster Map Network Explorer**: Displays 306 accounts separated cleanly into uniform `2×2` **Bot Rings (#1–#4)**, symmetric **Bridge Accounts** & **Impersonators** spine, and **Organic Community** grid with Ring filters, **Clean links** toggle, and 1-hop node isolation.
- **Investigate Hub (`InvestigateTab.tsx`)**:
  - **Check a Profile**: Live public OpenGraph/API metadata for Instagram, YouTube, GitHub, Bluesky & Threads (+ LinkedIn authwall screenshot/manual fallback).
  - **Check an Email**: Sender lookalike spoofing, urgency/OTP bait, link audit, raw SMTP `Received:` relay IPs, `SPF/DKIM/DMARC` status, DNS lookup, and **Mail-Server Geolocation**.
  - **Scan Screenshots**: Compact 3-column **At-a-Glance Annotated Screenshots** grid + fullscreen click-to-zoom lightbox + 3-zone **Hidden Bot Network Map**.
- **Dynamic Live Overview & Accuracy Telemetry (`trapnet/case_store.py`)**: Every scan automatically logs to SQLite (`investigation_events`) so **Overview** and **Accuracy** update dynamically—complete with **Accurate / Wrong** analyst verification buttons to compute live field accuracy alongside the 306-account Ground-Truth Benchmark.
- **One-Click Multi-Format Exports**: Export full benchmark reports directly from Overview in **PDF (`.pdf`)**, **Word (`.docx`)**, **Excel (`.xlsx`)**, and **JSON (`.json`)**.
- **20-Task Visual QA Factory & Frontier VLM Evaluation (`run_visual_qa_benchmark.py`)**: Benchmarks **Gemini 3.5 Flash-Lite (`80.0%`)** against offline CPU **TrapNet (`60.0%`)** across Profile Reading, Cross-Platform Threads, Email Phishing Visual QA, and Severe Blur/Compression (`0.6x + Q35`).

---

## Modern Tech Stack

- **Frontend**: React 19, TypeScript (strict), Vite 6, Tailwind CSS v4, Cytoscape.js, Recharts, Lucide Icons (`frontend/`)
- **Backend API**: FastAPI, Pydantic v2, Uvicorn, SQLite (`CaseStore`), SSE streaming, ReportLab / python-docx / openpyxl (`app.py`, API docs at `/docs`)
- **ML & Graph Intelligence**: PyTorch 2.x (`AvatarEmbedNet` + `CoordinationGNN` GraphSAGE), Sentence-BERT (`all-MiniLM-L6-v2`), RapidOCR (`onnxruntime`), NetworkX + Louvain, Scikit-learn (`HistGradientBoosting` + `LogisticRegression`), OpenCV, RapidFuzz (`trapnet/`)
- **Testing & CI/CD**: `pyproject.toml` (`uv`), `pytest` (`10/10` tests in `tests/test_trapnet.py`), multi-stage `Dockerfile`, GitHub Actions Docker CI (`.github/workflows/ci-docker.yml`)

---

## Project Structure & Track 2 Deliverables

- `TrapNet_Dataset/` — Synthetic social media world (`487` PNGs, profiles, comments, posts, edges, avatars, `annotations.json`, `ground_truth.json`, `generate.py`).
- `TrapNet_CrossPlatform/` — 8-domain synthetic benchmark across Facebook, WhatsApp, Instagram, Twitter/X, Snapchat, LinkedIn, GitHub, and Email Phishing (`generate_cross_platform_datasets.py`).
- `sample_screenshots/` — Real-world mobile Instagram screenshots for live Screenshot-to-Graph evaluation.
- `trapnet/` — Core Python package (`vision_ocr.py`, `nlp_engine.py`, `graph_engine.py`, `fusion_model.py`, `profile_analyzer.py`, `email_analyzer.py`, `image_forensics.py`, `case_store.py`, `pipeline.py`).
- `frontend/` — React 19 + TypeScript + Tailwind CSS v4 application (`npm run build` outputs to `frontend/dist/`).
- `models/` — Pre-trained weights (`avatar_cnn.pt`, `coordination_gnn.pt`, `trapnet_bundle.pkl`).
- `results/` — Ground-truth benchmark JSON/CSVs, `visual_tasks.json` (20 QA tasks), `vlm_evaluation_report.json`, `track2_ablation_and_stress.json` (with mutation sanity check), and evaluation charts.
- `docs/` — Submission deliverables:
  - `TrapNet_Track2_Presentation.pptx` (Official 11-slide Innodata/Hack2Skill deck)
  - `TRACK2_TECHNICAL_REPORT.md` & `TrapNet_Track2_Technical_Report.docx`
  - `TRACK2_VALIDATION_EVIDENCE.md` & `GOOGLE_TEMPLATE_COPY_PASTE.md`
  - `TrapNet_Walkthrough_Demo.mp4` (Narrated 10-scene demo)
  - `TrapNet_Walkthrough_Silent_For_Audio.mp4` (Clean silent video ready for custom background audio)
  - `DEMO_NARRATION_SCRIPT.md` (Exact scene-by-scene timestamps & script)
- `tests/` — Automated `pytest` integration suite (`10/10` passing).

---

## Quickstart (Local & Docker Judging)

1. Run evaluation benchmarks (optional — precomputed results already included in `results/`):
   ```powershell
   .\.venv\Scripts\python.exe train_and_evaluate.py
   .\.venv\Scripts\python.exe run_track2_evaluation.py
   .\.venv\Scripts\python.exe run_visual_qa_benchmark.py   # requires GEMINI_API_KEY
   ```
2. Build the React + TypeScript frontend:
   ```powershell
   cd frontend
   npm install
   npm run build
   ```
3. Run the full test suite (`10` tests):
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
4. Launch TrapNet locally:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000` (Swagger API docs at `http://127.0.0.1:8000/docs`).

5. Run via Docker (standard Track 2 evaluation container):
   ```bash
   docker build -t trapnet .
   docker run --rm trapnet pytest -v
   docker run -p 8000:8000 trapnet
   ```

---

## Hosting & Hackathon Submission Guide

- **Why NOT GitHub Pages:** GitHub Pages only serves static HTML/JS and cannot execute Python, FastAPI, PyTorch (`GraphSAGE` / CNN), `Sentence-BERT`, `RapidOCR`, or SQLite. All `/api/*` features require the Python backend.
- **Recommended Hosting (if deploying a live public URL):** Deploy this repository's `Dockerfile` directly on **Hugging Face Spaces (Docker SDK — free 16 GB RAM)**, **Google Cloud Run (`4 Gi` memory)**, **Railway**, or **Render** — serving both the React UI and Python ML backend together on port `8000`.
- **Hackathon Portal Submission Checklist:**
  1. **GitHub Repository URL:** `https://github.com/LobhasKul/TrapNet` (Runnable Source Code + Sample Outputs + Tests + CI)
  2. **Presentation Deck:** Upload `docs/TrapNet_Track2_Presentation.pptx`
  3. **Technical Report / Documentation:** Upload `docs/TrapNet_Track2_Technical_Report.docx` (and/or paste from `docs/GOOGLE_TEMPLATE_COPY_PASTE.md` + `docs/TRACK2_VALIDATION_EVIDENCE.md`)
  4. **Walkthrough Video:** Upload `docs/TrapNet_Walkthrough_Demo.mp4` (or `docs/TrapNet_Walkthrough_Silent_For_Audio.mp4` + custom audio synced with `docs/DEMO_NARRATION_SCRIPT.md`)
