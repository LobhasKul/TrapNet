# TrapNet — Track 2 Ready-to-Paste Guide (Google Doc & Google Slides Templates)

Use the sections below to populate the official Innodata AI Hackathon Track 2 **Technical Report (Google Doc)** and **Presentation Deck (Google Slides)** templates directly, or export from the pre-built [TrapNet_Track2_Technical_Report.docx](TrapNet_Track2_Technical_Report.docx) and [TrapNet_Track2_Presentation.pptx](TrapNet_Track2_Presentation.pptx).

---

## Part A: Google Doc Report — Copy-Paste Sections

### 1. Project Overview & Visual Problem Statement
**Track:** Track 2 — Visual Problem & Model Evaluation  
**Team Name:** EduSmashers (Team Leader: Devashree Bhadalkar)  
**System Name:** TrapNet — *"Where Deception Weaves a Web, We Cast the Net."*

Social media manipulation (coordinated bot rings, sockpuppet comment farms, impersonator accounts, and cross-cluster bridges) is rarely visible to human analysts via private platform APIs. Investigators, journalists, and trust-and-safety teams must audit suspicious activity using **social media screenshots and public profile URLs alone**, where labels are noisy and single-modality detectors are fragile.

**Image Family Selected:**
1. **`TrapNet_Dataset` (`487` rendered screenshots)**: Synthetic social media posts and profiles rendered with three realistic UI styles (light, dark, warm) and realistic visual degradations (Gaussian blur, sensor noise, JPEG compression, cropped bounding-box avatars), paired with exact pixel `annotations.json` and `ground_truth.json`.
2. **`TrapNet_CrossPlatform` (`7` social platforms)**: Platform-authentic rendered threads and profiles across Facebook, WhatsApp, Instagram, Twitter/X, Snapchat, LinkedIn, and GitHub.
3. **Real Mobile Instagram Captures (`4` real user screenshots)**: Two real spam-attacked Notification feeds (`15` extracted rows) and two organic author-reply Comments modals (`19` extracted comments) verifying zero false positives in benign human conversation.

---

### 2. Architecture & Model Choices
- **Vision & Universal OCR (`trapnet/vision_ocr.py`)**: Contrastive PyTorch CNN (`AvatarEmbedNet`, 64-dim L2-normalized embedding trained to be invariant to brightness/blur/crop) paired with `RapidOCR` (ONNX). Automatically routes across mobile Instagram Notifications, Instagram Comments modals, profile cards (including LinkedIn connections & GitHub repos), and 9+ social thread layouts.
- **NLP & Identity (`trapnet/nlp_engine.py`)**: Offline Sentence-BERT (`all-MiniLM-L6-v2`) concatenated with TF-IDF SVD, lexical stylometry, promotional trigger indicators, and leetspeak/homoglyph normalization (`s4na_gupta -> sana_gupta`, `ravi_youngg -> ravi_young`).
- **Graph & Community Engine (`trapnet/graph_engine.py`)**: 2-layer PyTorch GraphSAGE (`CoordinationGNN`) combined with multi-resolution Louvain modularity clustering (`res=1.25` for macro rings, `res=2.2` + structural hub heuristics for cross-cluster bridges).
- **Cross-Modal Fusion & Profile Analyzer (`trapnet/fusion_model.py`, `trapnet/profile_analyzer.py`)**: Combines Vision, NLP, and GNN evidence into per-account Coordination Scores, verifiable Provenance Cards, and live public profile audits (Instagram, Threads, YouTube RSS, GitHub REST API, Bluesky, Mastodon + non-bypassing login-wall fallback for LinkedIn/Facebook/TikTok/Snapchat).

---

### 3. Verified Quantitative Results & Model Findings (Strengths & Weaknesses)

#### Headline Ground-Truth Performance (`results/evaluation_report.json`)
| Metric | In-World Score | Held-Out Test Split | Zero-Shot Unseen World (`seed=99`) |
|---|---|---|---|
| Bot Cluster F1 | `100.0%` | `100.0%` | `100.0%` |
| Coordinated Account Count | `60 / 60` (`0` error) | — | `60 / 60` (`0` error) |
| Bridge Detection F1 | `100.0%` (`2/2`) | — | `100.0%` (`2/2`) |
| Impersonation Pair F1 | `100.0%` (`6/6`) | — | `100.0%` (`6/6`) |
| Comment Classification F1 (L1–L4) | `100.0%` (`298/298`) | `100.0%` | `99.83%` (`100.0%` test) |
| Provenance Precision | `100.0%` (`67/67`) | — | `100.0%` |

#### Modality Ablation (Strengths of Multimodal Fusion — `60` Held-Out Test Accounts)
- **Vision Only**: Precision `100.0%`, Recall `9.09%`, **F1 `16.67%`** — avatar clustering misses stealth bots (L3/L4) that use unique profile photos.
- **NLP Only**: **F1 `100.0%`** on clean text, but depends entirely on legible OCR text extraction.
- **Graph Only**: **F1 `100.0%`** when follow/reply structure exists, unavailable from single isolated screenshots.
- **Multimodal Fusion**: **F1 `100.0%`** — retains stability across text, visual, and structural evidence.

#### Visual Degradation Stress Test (Honest Weaknesses)
- **Baseline (Dataset Aug)**: OCR Recall `100.0%` · Text Sim `97.91%` · Avatar CNN Cosine `100.0%`
- **Moderate (`0.8x scale, blur 0.9, JPEG Q60`)**: OCR Recall drops to **`39.44%`** · Text Sim `62.20%` · Avatar CNN Cosine **`99.50%`**
- **Severe (`0.6x scale, blur 1.6, JPEG Q35`)**: OCR Recall drops to **`0.0%`** · Avatar CNN Cosine stays **`97.82%`**

#### Visual QA Task Factory (`20` Tasks — TrapNet vs. Frontier VLM `gemini-3.5-flash-lite`)
- **Profile Reading (`5` tasks)**: TrapNet `80.0%` vs Gemini **`100.0%`** (Gemini avoids single-character OCR typos like `miawrlght`).
- **Cross-Platform Bot QA (`5` tasks)**: TrapNet `80.0%` vs Gemini **`100.0%`**.
- **Email Phishing Visual (`5` tasks)**: TrapNet `80.0%` vs Gemini **`100.0%`**.
- **Blurred Visual Stress (`5` tasks, `0.6x + Blur 1.5 + Q35`)**: TrapNet `0.0%` vs Gemini **`20.0%`** — demonstrating that extreme blur/downscaling breaks *both* classical OCR and frontier multimodal VLMs (`nathan_das` hallucination vs `ethan_das`).
- **Overall (`20` Visual QA Tasks)**: TrapNet **`60.0%`** (100% offline/CPU) vs Gemini 3.5 Flash-Lite **`80.0%`**.

#### Cross-Platform Screenshot-Only F1 (`results/cross_platform_benchmark.json`)
- Facebook: `71.4%` (`16/29` extracted) · WhatsApp: `76.9%` (`29/29`) · Instagram: `83.3%` (`29/29`) · Twitter/X: `83.3%` (`29/29`) · Snapchat: `73.2%` (`33/29`).

---

### 4. Engineering Failures Caught & Fixes Documented
1. **Bot-Handler Bridge Recall (`50% → 100%`)**: Standard single-resolution Louvain merged connected rings through handler bridges. Adding `res=2.2` Louvain + structural co-cluster hub heuristics recovered `2/2` bridges (`100%`).
2. **Blurred Profile OCR Misrouting (`50% → 100%`)**: Downscaled profile cards misrouted as post comments. Adding aspect-ratio gating (`H <= 0.50*W`) + positional numeric fallback fixed handle & follower recall to `100%`.
3. **Quantized Instagram `7w` Emoji False Positives**: Week-bucketed organic timestamps gave `dt = 0`. Restricting short-burst emoji heuristics to sub-hour (`< 3600s`) intervals eliminated false positives (`0/19` on organic Comments sheet).
4. **Live Instagram Metadata Pre-Gating Bug**: Public Instagram profiles embed login footer links after valid OpenGraph metadata; parsing multiline HTML entities and counts before checking footer login links unlocked live public Instagram analysis.
5. **Mutation Sanity Check (`mutation_caught = true`)**: Inverting predicted bot labels caused Bot F1 to fall from `100.0%` to `0.0%`, confirming evaluation validity.

---

## Part B: Google Slides Deck — Slide-by-Slide Outline (6 Slides)
- **Slide 1 (Title & Pitch)**: *TrapNet: Turning Social Screenshots & Public Links into Verifiable Bot-Network Evidence* | Track 2: Visual Problem & Model Evaluation.
- **Slide 2 (Visual Problem & Image Family)**: Synthetic `487` augmented TrapNet images + `7`-platform `TrapNet_CrossPlatform` + Real Mobile Instagram screenshots.
- **Slide 3 (Multimodal Architecture)**: RapidOCR + `AvatarEmbedNet` CNN → Sentence-BERT + Stylometry + Homoglyphs → GraphSAGE GNN + Louvain → Cross-Modal Fusion & Provenance Cards.
- **Slide 4 (Quantitative Ground-Truth Benchmark)**: Include `results/network_detected.png` & KPIs (`100%` Cluster/Bridge/Impersonation F1, `100%` L1–L4 robustness, `100%` Seed `99` Zero-Shot F1).
- **Slide 5 (Strengths, Weaknesses & Failure Modes — Core Track 2 Findings)**: Include `results/track2_ablation_chart.png` & `results/track2_degradation_chart.png` (Vision Only `16.7%` F1 vs Fusion `100%`; OCR drops `100% → 39.4% → 0.0%` under severe blur while Avatar CNN stays `97.8%`).
- **Slide 6 (Real-World Validation & Live Demo)**: Cross-platform benchmark (`71.4%–83.3%` F1), real Instagram spam (`10/15` caught) vs organic (`0/19` FP), live Profile Link Analyzer (`virat.kohli`, `torvalds`), `8/8` passing pytest tests & mutation validation.
