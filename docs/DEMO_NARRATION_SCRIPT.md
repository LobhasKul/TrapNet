# TrapNet — 2.5-Minute Walkthrough Demo Narration Script

**Total Runtime:** ~2 minutes 20 seconds (`TrapNet_Walkthrough_Demo.mp4`)

- **[0:00 – 0:20] Intro & Reproducible CLI Validation**
  *"Hi judges — this is TrapNet, our Innodata AI Hackathon Track 2 submission for Visual Problem & Model Evaluation. Everything starts with our reproducible Python pipeline: running `run_track2_evaluation.py` and our `8`-test `pytest` suite verifies ground-truth clustering, modality ablation, visual degradation stress tests, and mutation sanity checks automatically."*

- **[0:20 – 0:50] Benchmark & Overview + Modality Ablation / Degradation Findings**
  *"Opening TrapNet's Benchmark & Overview tab, we measure accuracy against exact planted truth: `100%` Bot Cluster F1, `60/60` coordinated accounts detected, `100%` Bridge and Impersonation accuracy, and `100%` robustness across adversarial ladder levels L1 through L4. Scrolling to our Track 2 evaluation findings shows why multimodal fusion matters: Vision-only gets `16.7%` F1 when stealth bots rotate unique avatars, while Multimodal Fusion recovers `100%`. Under our visual stress test, RapidOCR recall drops from `100%` to `39.4%` at moderate blur and `0%` under severe `0.6x` compression — yet our `AvatarEmbedNet` CNN still preserves `97.8%` cosine similarity. Below that, we benchmark `7` cross-platform datasets (`71.4%–83.3%` screenshot-only F1)."*

- **[0:50 – 1:25] Live Profile Link Analyzer (Real Instagram + GitHub)**
  *"In the Profile Link Analyzer tab, pasting a real public Instagram URL like `instagram.com/virat.kohli` fetches un-gated OpenGraph metadata cleanly without bypassing any login walls — extracting `270M` followers, `280` following, `1,058` posts, bio text, and caching the real avatar for CNN impersonation checks, yielding `SAFE · GOOD · REAL PERSON` at `0.0%` risk. Similarly, `github.com/torvalds` queries GitHub's public REST API for `334K` followers and live commit activity, while login-gated platforms like LinkedIn cleanly display an access notice and let investigators attach screenshots or observed counts."*

- **[1:25 – 1:55] Live Screenshot-to-Graph Lab (Real Mobile Instagram Captures)**
  *"Switching to Screenshot-to-Graph Lab, we select our real mobile Instagram notification screenshots and run end-to-end OCR + NLP + clustering. TrapNet extracts handles, normalized timestamps, comments, and avatar crops directly from pixels, highlights repeated emoji-spam burst participants, builds the co-commenting graph live, and lets investigators save cases to SQLite."*

- **[1:55 – 2:20] Network Explorer & Closing Summary**
  *"Finally, the Network Explorer visualizes all `306` accounts, bot clusters, impersonation links, and cross-cluster bridge nodes interactively. TrapNet turns raw screenshots and public links into ground-truth-verified forensic evidence — thank you!"*
