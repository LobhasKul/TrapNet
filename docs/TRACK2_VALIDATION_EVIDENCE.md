# TrapNet — Track 2 Validation Evidence & Test Logs

## 1. Automated Unit & Integration Suite (`tests/test_trapnet.py`)
- `test_dataset_schema_and_ground_truth`: Verifies `306` accounts, `746` comments, `60` coordinated accounts, `6` impersonators.
- `test_homoglyph_impersonation_similarity`: Verifies `s4na_gupta -> sana_gupta`, `real_aarav.green -> aarav.green`, `hug017 ~ hugo17`, `ravi_youngg ~ ravi_young`.
- `test_ocr_profile_and_instagram_extraction`: Verifies TrapNet profile OCR (`@zoenair`, `1599` followers), real Instagram Notifications (`7` comments, `@des_teamgemini`), and real Instagram Comments Sheet (`@jayjogane.official`).
- `test_universal_cross_platform_social_parsing`: Verifies rendered screenshots across **X/Twitter, TikTok, Facebook, WhatsApp, Snapchat** + end-to-end multimodal spam clustering.
- `test_fastapi_and_case_store_endpoints`: Verifies `/api/health`, `/api/overview`, `/api/export-benchmark`, `/api/network` (`306` nodes), and SQLite `/api/cases` CRUD.
- `test_profile_link_analyzer_endpoint`: Verifies `/api/profile-presets` and `/api/analyze-profile` across TrapNet (`@zoenair` -> `SAFE / REAL PERSON`), LinkedIn Pro & Scam Bot, GitHub Airdrop Bot, and spam-augmented external profiles (`UNSAFE / BAD`).
- `test_universal_url_parsing_and_meta_decoding`: Verifies URL normalization across Instagram, Threads, Bluesky, Mastodon, YouTube, and LinkedIn plus multiline HTML-entity OpenGraph decoding.
- `test_email_fraud_analyzer_endpoint`: Verifies `/api/email-presets`, `/api/analyze-email` brand spoofing (`PayPal` phish -> `UNSAFE`), legitimate sender (`SAFE`), and email screenshot OCR detection.
- `test_visual_qa_tasks_and_vlm_report`: Verifies `results/visual_tasks.json` (`20` tasks with ground-truth keys) and `results/vlm_evaluation_report.json` (`Gemini 3.5 Flash-Lite` `80.0%` vs `TrapNet` `60.0%`).
- `test_track2_ablation_and_mutation_artifacts`: Verifies `results/track2_ablation_and_stress.json` ablation hierarchy, 3 degradation tiers, and `mutation_caught: true` (`10 passed` in `pytest -v`).

## 2. Visual QA & Frontier VLM Evaluation (`results/vlm_evaluation_report.json`)
- **20 Programmatic Visual QA Tasks**: `5` Profile Reading, `5` Cross-Platform Bot QA, `5` Blurred Visual Stress (`0.6x` + Blur `1.5` + `Q35`), and `5` Email Phishing Visual tasks.
- **Gemini 3.5 Flash-Lite (`v1beta` Interactions API)**: **`80.0%` overall accuracy** (`100%` Profile, `100%` Cross-Platform, `100%` Email, **`20%`** Blurred Visual Stress at `2,118 ms` avg).
- **TrapNet Offline Pipeline**: **`60.0%` overall accuracy** (`80%` Profile, `80%` Cross-Platform, `80%` Email, **`0%`** Blurred Visual Stress at `4,660 ms` avg, zero API cost).

### Live External Profile Link Verification (Observed)
- `https://www.instagram.com/virat.kohli/`: HTTP 200 live OpenGraph fetch (`270,000,000` followers, `280` following, `1,058` posts, cached avatar) -> `SAFE · GOOD · REAL PERSON` (`0.0%` risk).
- `https://www.instagram.com/jayjogane.official/`: HTTP 200 live OpenGraph fetch (`740` followers, `6,058` following, `24` posts, extracted bio, cached avatar) -> `CAUTION · SUSPICIOUS · REAL PERSON` (`42.9%` risk from follow asymmetry).
- `https://www.youtube.com/@GoogleDevelopers`: HTTP 200 + public Atom RSS (`2,690,000` subscribers, `6,100` videos) -> `SAFE · GOOD · REAL PERSON` (`23.0%` risk).
- `https://github.com/torvalds`: HTTP 200 public GitHub REST API (`334,092` followers, `0` following, `13` public repos) -> `SAFE · GOOD · REAL PERSON` (`22.5%` risk).

## 2. Mutation Testing Evidence (`results/track2_ablation_and_stress.json`)
To prove our evaluator and test suite fail when predictions are broken:
- **Clean Predictions**: Bot F1 = `1.0`, Impersonation Pair F1 = `1.0`
- **Mutated (Inverted Bot Labels + Cleared Impersonators)**: Bot F1 = `0.0`, Impersonation Pair F1 = `0.0` (`mutation_caught: true`)

## 3. Artifacts Generated in `results/`
- `evaluation_report.json` — Full `TrapNet_Dataset` + OCR + unseen `seed=99` metrics
- `cross_platform_benchmark.json` — Facebook, WhatsApp, Instagram, Twitter, Snapchat screenshot-only benchmark
- `track2_ablation_and_stress.json` — Modality ablation, visual degradation tiers, and mutation check
- `account_predictions.csv`, `comment_predictions.csv`, `cluster_predictions.json`, `impersonator_matches.json`, `bridge_accounts.json`, `provenance_cards.json`, `ocr_benchmark.json`, `instagram_sample_analysis.json`
- `robustness_curve.png`, `network_detected.png`, `track2_ablation_chart.png`, `track2_degradation_chart.png`
- `trapnet_cases.db` — SQLite case persistence database
