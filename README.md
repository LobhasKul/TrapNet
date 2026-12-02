<p align="left">
  <img src="docs/trapnet_logo.png" width="96" alt="TrapNet Logo" />
</p>

# TrapNet

> ***"Where Deception Weaves a Web, We Cast the Net."***

**A Multimodal, Ground-Truth-Verifiable Benchmark and Detector for Coordinated Inauthentic Behavior & Email Fraud**

TrapNet turns social media screenshots into structured forensic evidence by fusing **Vision & OCR**, **NLP & Stylometry**, and **Graph Neural Networks (GraphSAGE + Louvain)**, and evaluates its predictions against planted ground truth.

## Modern Tech Stack

- **Frontend**: React 19, TypeScript (strict), Vite 6, Tailwind CSS v4, Cytoscape.js, Recharts, Lucide Icons (`frontend/`)
- **Backend API**: FastAPI, Pydantic v2, Uvicorn (`app.py`, interactive OpenAPI docs at `/docs`)
- **ML & Graph Intelligence**: PyTorch 2.x (`AvatarEmbedNet` contrastive CNN + `CoordinationGNN` 2-layer GraphSAGE), Sentence-BERT (`all-MiniLM-L6-v2`), RapidOCR (`onnxruntime`), NetworkX + Louvain, Scikit-learn (`HistGradientBoosting` + `LogisticRegression`), OpenCV, RapidFuzz (`trapnet/`)
- **Testing & Packaging**: `pyproject.toml` (`uv`), `pytest` (`tests/test_trapnet.py`), multi-stage `Dockerfile`

## Project Structure

- `TrapNet_Dataset/` — Synthetic social media world (profiles, comments, posts, edges, events, avatars, augmented screenshots, `annotations.json`, `ground_truth.json`, and `generate.py`).
- `TrapNet_CrossPlatform/` — Synthetic multi-platform benchmarks and profile datasets across Facebook, WhatsApp, Instagram, Twitter/X, Snapchat, LinkedIn, and GitHub (`generate_cross_platform_datasets.py`).
- `sample_screenshots/` — Real-world mobile notification screenshots for live Screenshot-to-Graph testing.
- `trapnet/` — Core Python ML/DL/OCR/Graph/OSINT package (including `profile_analyzer.py` for live Instagram, Threads, YouTube, GitHub, Bluesky, Mastodon, and login-gated screenshot/manual analysis).
- `frontend/` — React 19 + TypeScript + Tailwind CSS v4 web application (compiled to `frontend/dist/`).
- `models/` — Trained model weights (`avatar_cnn.pt`, `coordination_gnn.pt`, `trapnet_bundle.pkl`).
- `results/` — Exported evaluation reports, predictions, provenance cards, Track 2 ablation/stress tests, and charts.
- `docs/` — Track 2 Technical Report & Validation Evidence (`.md`, `.docx`, and `.pptx`).
- `tests/` — Automated `pytest` test suite (`8` integration tests).

## Quickstart

1. Train, evaluate, and export results to `results/`:
   ```powershell
   .\.venv\Scripts\python.exe train_and_evaluate.py
   .\.venv\Scripts\python.exe run_track2_evaluation.py
   ```
2. Build the React + TypeScript frontend:
   ```powershell
   cd frontend
   npm install
   npm run build
   ```
3. Run tests:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
4. Launch the TrapNet web application:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
   ```
   Open http://127.0.0.1:8000 (API docs at http://127.0.0.1:8000/docs).

5. Run in Docker (judging environment):
   ```bash
   docker build -t trapnet .
   docker run --rm trapnet pytest -v
   docker run -p 8000:8000 trapnet
   ```
