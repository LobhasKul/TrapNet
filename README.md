<p align="left">
  <img src="docs/trapnet_logo.png" width="96" alt="TrapNet Logo" />
</p>

# TrapNet

> ***"Where Deception Weaves a Web, We Cast the Net."***

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Space-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/spaces/KLobhas/TrapNet)
[![Direct App](https://img.shields.io/badge/Open%20App-klobhas--trapnet.hf.space-16a34a?style=for-the-badge)](https://klobhas-trapnet.hf.space)
[![GitHub](https://img.shields.io/badge/GitHub-LobhasKul%2FTrapNet-181717?style=for-the-badge&logo=github)](https://github.com/LobhasKul/TrapNet)

**Team:** `EduSmashers` | **Leader:** `Devashree Bhadalkar`  
**Team Members:** `Lobhas Kulkarni`, `Sheetal Mandavakar`, `Gayatri Chaudhari`  
**Track:** Innodata AI Hackathon — Track 2 (*Visual Problem & Model Evaluation / Visual Task Factory*)

**A Multimodal, Ground-Truth-Verifiable Benchmark and Detector for Coordinated Inauthentic Behavior, Fake Profiles, & Email Phishing**

TrapNet converts social media screenshots, public profile links, and suspicious emails into structured forensic evidence by fusing **Vision & OCR**, **NLP & Stylometry**, **Zero-Telemetry Attribution & Location Clues**, and **Graph Neural Networks (GraphSAGE + Louvain)**.

---

## Live Links & Submission Summary

- **Live Deployed App:** [https://huggingface.co/spaces/KLobhas/TrapNet](https://huggingface.co/spaces/KLobhas/TrapNet) ([Direct Fullscreen View](https://klobhas-trapnet.hf.space))
- **Source Code & CI:** [https://github.com/LobhasKul/TrapNet](https://github.com/LobhasKul/TrapNet)
- **API Swagger Docs:** `/docs` on the running instance

---

## Key Capabilities & Innovations

- **Zero-Telemetry Attribution ([trapnet/image_forensics.py](trapnet/image_forensics.py))**: Even when social platforms strip EXIF and device metadata, TrapNet links bot rings using **Visual DNA (`AvatarEmbedNet` CNN + 64-bit `dHash`)**, **Language & Handle DNA (`Sentence-BERT` + homoglyph matcher)**, **Burst Timing & Regional Location Clues** (cities/countries, scripts, `+91/+1/+44` prefixes, `INR/UPI/HDFC/USD` payment rails, timestamps, intact EXIF GPS), and **GraphSAGE Ring Reconstruction**.
- **Organized Cluster Map Explorer**: Renders 306 accounts partitioned cleanly into uniform `2x2` **Bot Rings (#1-#4)**, symmetric **Bridge Accounts** & **Impersonators** spine, and **Organic Community** grid with Ring filters, **Clean links** toggle, and 1-hop node isolation.
- **Investigate Hub**:
  - **Check a Profile**: Live public OpenGraph/API metadata for Instagram, YouTube, GitHub, Bluesky, & Threads (+ LinkedIn authwall screenshot/manual fallback).
  - **Check an Email**: Sender lookalike spoofing, urgency/OTP bait, link audit, raw SMTP `Received:` relay IPs, `SPF/DKIM/DMARC` verification, DNS lookup, and **Mail-Server Geolocation**.
  - **Scan Screenshots**: 3-column **At-a-Glance Annotated Screenshots** grid + fullscreen lightbox + 3-zone **Hidden Bot Network Map**.
- **Dynamic Live Overview & Accuracy Telemetry ([trapnet/case_store.py](trapnet/case_store.py))**: Every scan logs to SQLite (`investigation_events`) so **Overview** and **Accuracy** update dynamically, complete with **Accurate / Wrong** analyst verification buttons to compute live field accuracy alongside the 306-account Ground-Truth Benchmark.
- **One-Click Multi-Format Exports**: Download full forensic reports directly from Overview in **PDF (`.pdf`)**, **Word (`.docx`)**, **Excel (`.xlsx`)**, and **JSON (`.json`)**.
- **20-Task Visual QA Factory & VLM Benchmark (`run_visual_qa_benchmark.py`)**: Benchmarks **Gemini 3.5 Flash-Lite (`80.0%`)** against offline CPU **TrapNet (`60.0%`)** across Profile Reading, Cross-Platform Threads, Email Phishing Visual QA, and Severe Blur/Compression (`0.6x + Q35`).

---

## Tech Stack

- **Frontend**: React 19, TypeScript (strict), Vite 6, Tailwind CSS v4, Cytoscape.js, Recharts, Lucide Icons (`frontend/`)
- **Backend API**: FastAPI, Pydantic v2, Uvicorn, SQLite (`CaseStore`), SSE streaming, ReportLab / python-docx / openpyxl (`app.py`, port `8000` locally/Docker or `7860` via `python app.py` on Hugging Face Spaces)
- **ML & Graph Intelligence**: PyTorch 2.x (`AvatarEmbedNet` + `CoordinationGNN` GraphSAGE), Sentence-BERT (`all-MiniLM-L6-v2`), RapidOCR (`onnxruntime`), NetworkX + Louvain, Scikit-learn (`HistGradientBoosting` + `LogisticRegression`), OpenCV, RapidFuzz (`trapnet/`)
- **Testing & CI/CD**: `pyproject.toml` (`uv`), `pytest` (`10/10` tests in `tests/test_trapnet.py`), multi-stage `Dockerfile`, `packages.txt`, GitHub Actions Docker CI (`.github/workflows/ci-docker.yml`)

---

## Repository Layout

- `TrapNet_Dataset/` — Synthetic social media world (`487` PNGs, profiles, comments, posts, edges, avatars, `annotations.json`, `ground_truth.json`, `generate.py`)
- `TrapNet_CrossPlatform/` — 8-domain benchmark across Facebook, WhatsApp, Instagram, Twitter/X, Snapchat, LinkedIn, GitHub, and Email Phishing (`generate_cross_platform_datasets.py`)
- `sample_screenshots/` — Real-world mobile Instagram screenshots for Screenshot-to-Graph evaluation
- `trapnet/` — Core detection, OCR, NLP, forensics, SQLite persistence, and GNN pipeline package
- `frontend/` — React 19 + TypeScript application (`frontend/dist/` prebuilt for zero-node runtime deployment)
- `models/` — Pre-trained checkpoints (`avatar_cnn.pt`, `coordination_gnn.pt`, `trapnet_bundle.pkl`)
- `results/` — Ground-truth evaluation metrics, `visual_tasks.json`, `vlm_evaluation_report.json`, and `track2_ablation_and_stress.json`
- `docs/` — Submission assets:
  - `TrapNet Solution Deck.pdf` & `Team EduSmashers TrapNet.pdf` (Official Innodata/Hack2Skill presentation & summary)
  - `TRACK2_TECHNICAL_REPORT.md` & `TrapNet_Track2_Technical_Report.docx`
  - `TRACK2_VALIDATION_EVIDENCE.md` & `GOOGLE_TEMPLATE_COPY_PASTE.md`
  - `DEMO_NARRATION_SCRIPT.md` (Exact timestamps & voiceover script)
- `tests/` — Automated `pytest` integration suite (`10/10` passing)

---

## Quickstart (Local, Docker, & Hugging Face Spaces)

### 1. Run Locally (Python + Uvicorn)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` (API documentation at `http://127.0.0.1:8000/docs`).

*(Optional: rebuild frontend in `frontend/` with `npm install && npm run build`, or re-run benchmarks via `train_and_evaluate.py`, `run_track2_evaluation.py`, and `run_visual_qa_benchmark.py`.)*

### 2. Run via Docker
```powershell
docker build -t trapnet .
docker run --rm trapnet pytest -v
docker run -p 8000:8000 trapnet
```

### 3. Deploy on Hugging Face Spaces (Free Tier — Gradio SDK + CPU Basic)
Because Hugging Face gates Docker Spaces behind PRO, TrapNet runs directly on the **free `Gradio` SDK + `CPU basic` (16 GB RAM)** tier using `packages.txt`, `requirements.txt`, and `python app.py` (binding FastAPI + Uvicorn to `0.0.0.0:7860`).

---

## Future Scope

- **Real-Time Browser Extension & Platform Plugins**: Build a lightweight Chrome/Edge extension to flag suspicious profiles, coordinated comment rings, and phishing links directly in-feed without manual screenshot uploads.
- **Authenticated & Multi-Platform API Ingestion**: Add OAuth-based read-only connectors (e.g., X/Twitter API, Bluesky Firehose, Reddit, Telegram) to replace manual/authwall fallbacks with continuous graph streaming.
- **Temporal & Dynamic Graph Neural Networks (T-GNN)**: Upgrade the static GraphSAGE + Louvain pipeline to temporal graph models (e.g., TGN / DyGNN) to track how bot rings evolve, go dormant, and re-activate across campaigns.
- **Deepfake & AI-Generated Avatar/Media Detection**: Integrate frequency-domain and diffusion-artifact detectors alongside `AvatarEmbedNet` and `dHash` to catch synthetic faces (StyleGAN, Midjourney, Flux) and AI-generated scam media.
- **Audio, Video & Voice-Clone Scam Detection**: Extend multimodal forensics beyond static screenshots to analyze short-form video (Reels/Shorts/TikTok) and voice notes for deepfake audio, lip-sync anomalies, and scripted scam narration.
- **Multilingual & Regional Script Expansion**: Fine-tune `Sentence-BERT` embeddings and OCR pipelines for non-Latin scripts (Devanagari, Arabic, Cyrillic, CJK) and code-mixed text (e.g., Hinglish) to improve cross-region attribution.
- **Active Learning & Human-in-the-Loop Retraining**: Connect the **Accurate / Wrong** analyst verification telemetry in [`trapnet/case_store.py`](trapnet/case_store.py) to an automated retraining pipeline so field feedback continuously improves model weights.
- **Adversarial Robustness & Evasion Testing**: Stress-test OCR, `dHash`, and GNN detectors against deliberate evasion tactics such as adversarial noise, heavy cropping, Unicode homoglyph obfuscation, and sleep-delay botnets.
- **Live URL & Attachment Sandboxing**: Integrate headless-browser / sandboxed detonation for suspicious links and email attachments to capture redirect chains and credential-harvesting pages.
- **Enterprise SIEM / SOAR & Threat-Intel Exports**: Add STIX/TAXII threat-intelligence feeds, webhook alerts, and Slack/Microsoft Teams/Splunk integrations for SOC analysts.
- **Automated Takedown & Abuse Reporting Workflows**: Generate platform-ready abuse/phishing takedown packets (with graph evidence, timestamps, and header proofs) for registrars, hosting providers, and trust-and-safety teams.
- **Privacy-Preserving Federated Learning**: Enable organizations and SOC teams to collaboratively train and update bot-ring and phishing models without sharing sensitive raw screenshots, emails, or PII.
- **Expanded Cross-Platform Benchmark & Open Evaluation**: Grow `TrapNet_CrossPlatform/` to include emerging decentralized and messaging networks (Mastodon, Discord, Signal/Telegram channels) and publish a public leaderboard for VLM vs. offline forensic models.
- **Edge / On-Device Quantized Inference**: Quantize `AvatarEmbedNet`, `Sentence-BERT`, and `RapidOCR` (INT8/ONNX) for faster, low-memory execution on edge devices or air-gapped environments.

---

## Team & Contributions

| Member | Role | Key Contributions |
| :--- | :--- | :--- |
| **Lobhas Kulkarni** | Lead Developer & Architect | End-to-end system design & implementation (ML/GNN pipeline, FastAPI backend, React frontend), VLM benchmarking, Docker CI/CD, Hugging Face & GitHub deployment, technical documentation, and presentation deck |
| **Devashree Bhadalkar** | Team Leader & Media | Team coordination, walkthrough video production & audio narration, problem framing, and submission review |
| **Sheetal Mandavakar** | Research & QA Support | Literature/domain research, test case validation, and dataset verification |
| **Gayatri Chaudhari** | Documentation & Testing Support | UI/UX feedback, sample screenshot collection, and report proofreading |

---

## Hackathon Portal Submission Checklist

1. **Live Demo URL:** `https://huggingface.co/spaces/KLobhas/TrapNet`
2. **GitHub Repository URL:** `https://github.com/LobhasKul/TrapNet`
3. **Presentation Deck:** Upload `docs/TrapNet Solution Deck.pdf`
4. **Technical Report:** Upload `docs/TrapNet_Track2_Technical_Report.docx` (and reference `docs/GOOGLE_TEMPLATE_COPY_PASTE.md`)
5. **Walkthrough Video:** [Watch on Google Drive](https://drive.google.com/file/d/1KiQSoylgHGAICkbIQ538kinCyLczAaU_/view?usp=sharing) (script in `docs/DEMO_NARRATION_SCRIPT.md`)
