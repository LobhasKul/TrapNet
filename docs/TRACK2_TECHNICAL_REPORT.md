# TrapNet — Innodata AI Hackathon Track 2 Technical Report

**Track**: Track 2 — Visual Problem & Model Evaluation  
**Project**: TrapNet — *"Where Deception Weaves a Web, We Cast the Net."*  
**Description**: A Multimodal, Ground-Truth-Verifiable Benchmark and Detector for Coordinated Inauthentic Behavior & Email Fraud  
**Codebase**: `D:\TrapNet` (`trapnet/`, `app.py`, `frontend/`, `train_and_evaluate.py`, `run_track2_evaluation.py`, `generate_cross_platform_datasets.py`)

---

## 1. Visual Problem & Image Family Definition

### Selected Image Family
Social media screenshots across heterogeneous platforms and rendering conditions:
1. **TrapNet Synthetic Social Screenshots** (`TrapNet_Dataset/images/`, 487 images): Light, dark, and warm themes of post comment threads (`720px` wide) and user profiles (`640×250`), augmented with downscaling (`0.75x–1.0x`), brightness/contrast jitter, Gaussian blur (`0.5–1.2`), Gaussian pixel noise (`sigma 3–9`), and JPEG compression (`Q 35–85`).
2. **Cross-Platform Synthetic Screenshots** (`TrapNet_CrossPlatform/`, 20 images across 5 platforms): Rendered UI threads and group chats for **Facebook**, **WhatsApp**, **Instagram**, **Twitter/X**, and **Snapchat**.
3. **Real-World Mobile Screenshots** (`sample_screenshots/`): Real mobile **Instagram Notifications** feeds (`instagram_notifications_1.jpg`, `instagram_notifications_2.jpg`) containing a live spam burst, and **Instagram Comments Sheets** (`instagram_comments_1.jpg`, `instagram_comments_2.jpg`) containing organic community emojis and creator replies.

### Practical Impact
Trust-and-safety analysts and investigative journalists rarely have direct platform API or follower-graph access; evidence arrives as screenshots. TrapNet reconstructs the hidden interaction graph, identifies coordinated bot clusters, links visual/handle impersonators, discovers cross-community bridge accounts, and produces **verifiable provenance cards** verified against planted ground truth.

---

## 2. System Architecture & Model Choices

| Component | Module | Model / Algorithm | Role |
|---|---|---|---|
| **Vision & Avatar CNN** | `trapnet/vision_ocr.py` | `AvatarEmbedNet` (4-layer ConvNet, NT-Xent contrastive loss) + normalized spatial RGB + 3×3 HSV + 4×4 Sobel edge-orientation features | Matches reused and cropped/brightened impersonator avatars across screenshots |
| **Layout-Aware OCR** | `trapnet/vision_ocr.py` | `RapidOCR` (`onnxruntime` PP-OCR) + `1.8x` bicubic upscaling + platform classifier + universal row segmenter | Extracts `@handles`, timestamps (`1m`, `7w`, `10:21 AM`), comment text, counts, and avatar/thumbnail crops |
| **NLP & Identity** | `trapnet/nlp_engine.py` | `SentenceTransformer("all-MiniLM-L6-v2")` + char/word TF-IDF SVD + stylometry + `LogisticRegression` & `HistGradientBoosting` + homoglyph normalizer | Detects copy-paste (L1), paraphrased templates (L2), human-prefix spam (L3), subtle brand promotion (L4), and handle typosquatting |
| **Graph & GNN** | `trapnet/graph_engine.py` | 2-layer PyTorch `CoordinationGNN` (GraphSAGE) + multi-resolution Louvain (`res=1.25, 2.2`) + Participation Coefficient | Captures co-targeting bursts, intra-cluster density, and bridges (`bot_handler` & `benign_community_bridge`) |
| **Cross-Modal Fusion** | `trapnet/fusion_model.py` | `MultimodalFusionDetector` (`LogisticRegression` + `HistGradientBoosting`) + Provenance Card builder | Fuses Vision, NLP, and Graph signals into per-account Coordination Scores & verifiable evidence trails |
| **Web Application** | `app.py`, `frontend/` | FastAPI + Pydantic v2 + SQLite (`CaseStore`) + SSE streaming; React 19 + TypeScript + Tailwind CSS v4 + Cytoscape.js + Recharts | Live dashboard for Benchmark Overview, Profile Link Analyzer, Screenshot-to-Graph Lab, Network Explorer, Forensics, & Generator |

**Leak-Free Training Discipline**: All trainable models (`AvatarEmbedNet`, `NLPEngine`, `CoordinationGNN`, `MultimodalFusionDetector`) are trained strictly on the `train` split of `TrapNet_Dataset/annotations.json`, threshold-tuned on `val`, and evaluated on `test` plus a newly generated unseen synthetic world (`seed=99`).

---

## 3. Task Variation Strategy (5 Distinct Visual Evaluation Tasks)

1. **Task 1 — Screenshot-to-Graph Post & Difficulty Ladder Detection**: Reconstruct co-commenting networks and classify bot comments across escalating adversarial levels (L1 copy-paste &rarr; L4 subtle brand promotion).
2. **Task 2 — Visual + Handle Profile Impersonation Linking**: Match edited/cropped impersonator avatars (`edit_avatar`) and homoglyph handles (`s4na_gupta` &rarr; `sana_gupta`) to high-follower targets.
3. **Task 3 — Bridge Account Discovery**: Separate `bot_handler` bridges (`b0241` linking bot clusters) from `benign_community_bridge` accounts (`u0173` linking organic communities).
4. **Task 4 — Cross-Platform Screenshot Generalization**: Evaluate screenshot-only detection across 5 platform UIs (`Facebook`, `WhatsApp`, `Instagram`, `Twitter/X`, `Snapchat`) plus real mobile Instagram screenshots.
5. **Task 5 — Modality Ablation & Visual Degradation Stress Test**: Quantify single-modality vs. fused performance and measure OCR/CNN breakdown across blur, downscaling, and JPEG compression.

---

## 4. Quantitative Findings: Model Strengths & Weaknesses

### A. Benchmark Performance (`results/evaluation_report.json`)
- **Bot Cluster Detection (`TrapNet_Dataset`, overall & held-out `test`)**: Precision `1.0`, Recall `1.0`, F1 `1.0`, Bot Cluster ARI `1.0`, NMI `1.0` (`4/4` clusters).
- **Coordinated Account Count**: Predicted `60` vs. True `60` (`0` absolute error).
- **Bridge Detection**: Precision `1.0`, Recall `1.0`, F1 `1.0` (`2/2` bridges, exact type matches `2/2`).
- **Impersonation Detection**: `6/6` exact pairs (`1.0` F1), account accuracy `1.0`, avatar-match precision `0.88`, recall `1.0`.
- **Adversarial Difficulty Ladder (L1–L4)**: `1.0` F1 across all four levels.
- **Zero-Shot Unseen World (`seed=99`)**: Bot F1 `1.0`, Comment F1 `0.9983`, Coordinated count `60/60`.
- **Real-World Instagram Screenshots (`sample_screenshots/`)**:
  - Spam Notifications (`instagram_notifications_1/2.jpg`): `15` comments extracted, `10` flagged suspicious, `2` clusters reconstructed.
  - Organic Comments (`instagram_comments_1/2.jpg`): `19` comments/replies extracted, `0` false positives.

### B. Modality Ablation (`results/track2_ablation_and_stress.json`)
Evaluated on the `60` held-out `test`-split accounts (`11` bots):
- **Vision Only (Avatar similarity)**: Precision `1.000`, Recall **`0.0909`**, **F1 `0.1667`**, Accuracy `0.8333`
- **NLP Only (Comment scores & similarity)**: Precision `1.000`, Recall `1.000`, **F1 `1.000`**, Accuracy `1.000`
- **Graph Only (Topology & bursts)**: Precision `1.000`, Recall `1.000`, **F1 `1.000`**, Accuracy `1.000`
- **Multimodal Fusion**: Precision `1.000`, Recall `1.000`, **F1 `1.000`**, Accuracy `1.000`

**Key Finding**: Vision alone catches only `9.1%` of test bots because Level 3 and Level 4 bots use *unique* avatars (only Levels 1–2 reuse avatars). However, Vision is indispensable for linking impersonators who copy/crop a victim's profile picture.

### C. Visual Degradation Stress Test (`results/track2_ablation_and_stress.json`)
| Degradation Tier | OCR Comment Recall | OCR Text Similarity | Avatar CNN Cosine Retention |
|---|---|---|---|
| Baseline (Dataset Aug) | **1.0000** | **0.9791** | **1.0000** |
| Moderate (`0.8x` scale, Blur `0.9`, JPEG `Q=60`) | **0.3944** | **0.6220** | **0.9950** |
| Severe (`0.6x` scale, Blur `1.6`, JPEG `Q=35`) | **0.0000** | **0.0000** | **0.9782** |

**Key Finding (Strength vs. Weakness)**:
- **Strength**: `AvatarEmbedNet` + HSV/Sobel descriptors are virtually invariant to severe downscaling and JPEG compression (`0.9782` cosine retention at `0.6x` + blur `1.6` + `Q=35`).
- **Weakness**: Classic OCR (`RapidOCR`) collapses sharply when text height shrinks under `0.6x–0.8x` scaling plus Gaussian blur (`1.00 -> 0.394 -> 0.00` recall), which is the primary bottleneck for ultra-low-resolution screenshots.

### D. Cross-Platform Generalization (`results/cross_platform_benchmark.json`)
- **Instagram**: `29/29` extracted, Recall `1.000`, Precision `0.7143`, F1 `0.8333`
- **Twitter/X**: `29/29` extracted, Recall `1.000`, Precision `0.7143`, F1 `0.8333`
- **WhatsApp**: `29/29` extracted, Recall `1.000`, Precision `0.6250`, F1 `0.7692`
- **Snapchat**: `33` extracted (`29` true), Recall `1.000`, Precision `0.5769`, F1 `0.7317`
- **Facebook**: `16/29` extracted, Recall `0.6667`, Precision `0.7692`, F1 `0.7143`

**Key Finding (Weakness)**: Rounded card layouts without `@handle` prefixes (Facebook) occasionally merge adjacent comment blocks (`16/29` extracted), whereas `@handle`-anchored or chat-bubble layouts achieve `100%` recall.

### E. Visual QA Task Factory & Frontier VLM Benchmark (`results/visual_tasks.json`, `results/vlm_evaluation_report.json`)
To satisfy the Visual Task Factory requirement directly, [run_visual_qa_benchmark.py](file:///D:/TrapNet/run_visual_qa_benchmark.py) programmatically constructs `20` visual-understanding Q&A tasks with exact deterministic verifiers across four categories and evaluates **TrapNet (Offline OCR+CNN+NLP)** head-to-head against a frontier multimodal VLM (**`gemini-3.5-flash-lite`** via Google GenAI Interactions API):

| Visual QA Category (`5` tasks each) | TrapNet Offline Acc | Gemini 3.5 Flash-Lite Acc | TrapNet Avg Latency | Gemini Avg Latency |
|---|---|---|---|---|
| **Profile Reading** (`handle` + `followers`) | `80.0%` (`4/5`) | **`100.0%` (`5/5`)** | `3,316 ms` | `2,248 ms` |
| **Cross-Platform Bot QA** (`FB, WA, IG, X, Snap`) | `80.0%` (`4/5`) | **`100.0%` (`5/5`)** | `8,656 ms` | `3,201 ms` |
| **Blurred Visual Stress** (`0.6x` + Blur `1.5` + `Q35`) | `0.0%` (`0/5`) | **`20.0%` (`1/5`)** | `1,923 ms` | `1,518 ms` |
| **Email Phishing Visual** (`PHISHING` vs `LEGITIMATE`) | `80.0%` (`4/5`) | **`100.0%` (`5/5`)** | `4,745 ms` | `1,505 ms` |
| **Overall (`20` Visual QA Tasks)** | **`60.0%` (`12/20`)** | **`80.0%` (`16/20`)** | `4,660 ms` | `2,118 ms` |

**Frontier VLM Findings (Strengths & Weaknesses)**:
- **VLM Strengths**: Semantic layout invariance — `gemini-3.5-flash-lite` scored `100%` on Profile Reading (catching RapidOCR typos such as `miawright` misread as `miawrlght`), `100%` on Cross-Platform Bot QA (avoiding TrapNet's false positive on the organic Snapchat control), and `100%` on Email Phishing Visual tasks.
- **Shared Visual Bottleneck**: Under severe `0.6x` downscaling + Gaussian blur `1.5` + JPEG `Q35`, even the frontier multimodal VLM dropped from `100%` down to **`20%` (`1/5`)** (e.g., hallucinating `nathan_das` instead of `ethan_das` on `qa_stress_00`), demonstrating why specialized multi-image graph + visual CNN pipelines remain essential alongside VLMs.

---

## 5. Documented Failure Cases & Engineering Fixes

1. **Windows Font Crash in Synthetic Generator**: `TrapNet_Dataset/generate.py` hard-coded `/usr/share/fonts/...` which raised `AttributeError: 'NoneType' object has no attribute 'read'` on Windows. *Fix*: Added cross-platform Windows SegoeUI/Arial + `load_default()` fallback.
2. **Bot-Handler Bridge Missed (`0.5 -> 1.0` Recall)**: Standard Louvain (`res=1.0`) merged `cluster_0` and `cluster_1` through handler `b0241`, hiding its cross-cluster span. *Fix*: Multi-resolution Louvain (`res=2.2`) + `is_bot_bridge_hub` structural check raised bridge F1 from `0.6667` to `1.0`.
3. **Profile OCR Aspect & Label Misclassification (`0.5 -> 1.0` Accuracy)**: Blurred `"Followers"`/`"Posts"` labels caused profiles to route into the post parser. *Fix*: Aspect-ratio guard (`H <= 0.50*W`) + left-to-right positional fallback on numeric stat boxes.
4. **Coarse `7w` Timestamp False Positives on Organic Instagram Comments**: Week-quantized emoji reactions (`7w` ago) had `dt = 0`, mimicking a burst. *Fix*: Restricted emoji-burst correlation to sub-hour (`< 3600s`) timestamps and exempted post-`Author` replies (`0/19` false positives).
5. **CLAHE Over-Sharpening on Light Profiles**: Applying CLAHE + unsharp masking indiscriminately degraded light-theme `@` symbol recognition (`1.0 -> 0.625`). *Fix*: Reverted unconditional CLAHE, restoring `1.0` profile handle accuracy.

---

## 6. Declared Models, Tools & Reproducibility
- **Models & Libraries**: PyTorch 2.15, Sentence-Transformers (`all-MiniLM-L6-v2`), RapidOCR (`rapidocr-onnxruntime` 1.4.4), Google GenAI (`gemini-3.5-flash-lite` & `gemini-3.8-flash-tts`), Scikit-learn 1.9, NetworkX 3.7, `python-louvain` 0.16, OpenCV, Pillow, RapidFuzz, FastAPI, React 19, TypeScript, Vite 6, Tailwind CSS v4, Cytoscape.js, Recharts.
- **Reproduce End-to-End**:
  ```powershell
  .\.venv\Scripts\python.exe train_and_evaluate.py
  .\.venv\Scripts\python.exe generate_cross_platform_datasets.py
  .\.venv\Scripts\python.exe run_track2_evaluation.py
  .\.venv\Scripts\python.exe run_visual_qa_benchmark.py
  .\.venv\Scripts\python.exe -m pytest -v
  ```
  ```
