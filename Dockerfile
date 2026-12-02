# Multi-stage Dockerfile: React/TypeScript frontend + FastAPI/PyTorch backend
FROM node:22-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 fonts-dejavu-core && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Pre-cache Sentence-BERT and RapidOCR ONNX weights so container runs offline cleanly
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2'); from rapidocr_onnxruntime import RapidOCR; RapidOCR()"

COPY trapnet/ ./trapnet/
COPY app.py train_and_evaluate.py run_track2_evaluation.py generate_cross_platform_datasets.py export_submission_docs.py ./
COPY tests/ ./tests/
COPY TrapNet_Dataset/ ./TrapNet_Dataset/
COPY TrapNet_CrossPlatform/ ./TrapNet_CrossPlatform/
COPY sample_screenshots/ ./sample_screenshots/
COPY models/ ./models/
COPY results/ ./results/
COPY docs/ ./docs/
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
