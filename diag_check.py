"""Overfitting / underfitting diagnostic for TrapNet trained models."""
import json, pickle, numpy as np, torch

# ── Load bundle ───────────────────────────────────────────────────────────────
bundle = pickle.load(open("models/trapnet_bundle.pkl", "rb"))
nlp    = bundle["nlp"]
fusion = bundle["fusion"]

# ── 1. NLP internals ─────────────────────────────────────────────────────────
print("=== NLP ENGINE ===")
print(f"  HGB max_depth        : {nlp.hgb.max_depth}")
print(f"  HGB l2_regularization: {nlp.hgb.l2_regularization}")
print(f"  HGB early_stopping   : {nlp.hgb.early_stopping}")
print(f"  HGB n_iter_no_change : {nlp.hgb.n_iter_no_change}")
try:
    print(f"  HGB actual iters used: {nlp.hgb.n_iter_}")
    if hasattr(nlp.hgb, "validation_score_") and nlp.hgb.validation_score_ is not None:
        vs = nlp.hgb.validation_score_
        print(f"  HGB val score (first→last): {vs[0]:.4f} → {vs[-1]:.4f}  (len={len(vs)})")
except Exception as e:
    print(f"  (could not read n_iter_: {e})")
print(f"  LR C (regularization): {nlp.lr.C}")

# ── 2. Fusion internals ───────────────────────────────────────────────────────
print()
print("=== FUSION MODEL ===")
print(f"  HGB max_depth        : {fusion.hgb.max_depth}")
print(f"  HGB l2_regularization: {fusion.hgb.l2_regularization}")
print(f"  HGB early_stopping   : {fusion.hgb.early_stopping}")
try:
    print(f"  HGB actual iters used: {fusion.hgb.n_iter_}")
    if hasattr(fusion.hgb, "validation_score_") and fusion.hgb.validation_score_ is not None:
        vs = fusion.hgb.validation_score_
        print(f"  HGB val score (first→last): {vs[0]:.4f} → {vs[-1]:.4f}  (len={len(vs)})")
except Exception as e:
    print(f"  (could not read n_iter_: {e})")
print(f"  LR C                 : {fusion.lr.C}")
print(f"  Bot threshold        : {fusion.bot_threshold}")
print(f"  Comment threshold    : {fusion.comment_threshold}")

# ── 3. GNN weight magnitudes ──────────────────────────────────────────────────
print()
print("=== GNN WEIGHTS (large abs values → possible overfit) ===")
gnn_state = bundle["gnn_state"]
for k, v in gnn_state.items():
    if "weight" in k and v.dim() == 2:
        print(f"  {k}")
        print(f"    mean_abs={v.abs().mean():.4f}  max_abs={v.abs().max():.4f}  std={v.std():.4f}")

# ── 4. Result-file diagnostics ────────────────────────────────────────────────
report   = json.load(open("results/evaluation_report.json"))
ablation = json.load(open("results/track2_ablation_and_stress.json"))
cp       = json.load(open("results/cross_platform_benchmark.json"))

print()
print("=== TRAIN vs TEST GAPS ===")
bot_train = report["cluster_detection"]["overall_bot_accounts"]["f1"]
bot_test  = report["cluster_detection"]["heldout_test_accounts"]["f1"]
cm_train  = report["comment_classification"]["overall"]["f1"]
cm_test   = report["comment_classification"]["heldout_test"]["f1"]
print(f"  Bot detection  train={bot_train:.4f}  test={bot_test:.4f}  gap={bot_train-bot_test:+.4f}")
print(f"  Comment detect train={cm_train:.4f}  test={cm_test:.4f}  gap={cm_train-cm_test:+.4f}")

print()
print("=== UNSEEN WORLD (seed=99, zero-shot) ===")
uw = report["unseen_world_zero_shot_benchmark"]
uw_bot = uw["cluster_detection"]["overall_bot_accounts"]["f1"]
uw_cm  = uw["comment_classification"]["overall"]["f1"]
uw_prec= uw["comment_classification"]["overall"]["precision"]
uw_rec = uw["comment_classification"]["overall"]["recall"]
print(f"  Bot F1          : {uw_bot:.4f}  (drop={bot_train-uw_bot:+.4f})")
print(f"  Comment F1      : {uw_cm:.4f}  (drop={cm_train-uw_cm:+.4f})")
print(f"  Comment Prec    : {uw_prec:.4f}")
print(f"  Comment Recall  : {uw_rec:.4f}")

print()
print("=== CROSS-PLATFORM (never-seen layouts) ===")
f1s = []
for plat, v in cp.items():
    f1s.append(v["f1"])
    print(f"  {v['platform']:12s}  F1={v['f1']:.4f}  P={v['precision']:.4f}  R={v['recall']:.4f}  ({v['comments_extracted']}/{v['true_comments']})")
print(f"  Mean F1: {np.mean(f1s):.4f}")

print()
print("=== MODALITY ABLATION (test split, 60 accs, 11 bots) ===")
ma = ablation["modality_ablation"]
for mod in ["vision_only","nlp_only","graph_only","multimodal_fusion"]:
    m = ma[mod]
    print(f"  {mod:22s}  F1={m['f1']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}")

print()
print("=== VISUAL DEGRADATION ===")
for t in ablation["visual_degradation_stress_test"]:
    print(f"  {t['tier']}")
    print(f"    OCR_recall={t['ocr_comment_recall']:.4f}  text_sim={t['ocr_text_similarity']:.4f}  avatar_CNN={t['avatar_embedding_cosine']:.4f}")

print()
print("=== ADVERSARIAL LADDER ===")
for k, v in report["adversarial_difficulty_ladder"].items():
    print(f"  {k} ({v['description'][:38]:38s})  recall={v['recall']:.4f}  f1={v['f1_vs_organic']:.4f}")

print()
print("=== OCR BENCHMARK ===")
ocr = report["ocr_benchmark"]
for k, v in ocr.items():
    if isinstance(v, float):
        print(f"  {k}: {v:.4f}")

print()
print("=== FINAL VERDICT ===")
gaps = [
    abs(bot_train - bot_test),
    abs(cm_train  - cm_test),
    abs(bot_train - uw_bot),
    abs(cm_train  - uw_cm),
]
max_gap = max(gaps)
avg_cp  = float(np.mean(f1s))
print(f"  Max train→test/unseen gap : {max_gap:.4f}")
print(f"  Cross-platform avg F1     : {avg_cp:.4f}")
print(f"  Unseen world bot F1       : {uw_bot:.4f}")
print(f"  Unseen world comment F1   : {uw_cm:.4f}")

OVERFIT_THRESHOLD   = 0.05   # train-test gap > 5% = overfit risk
UNDERFIT_THRESHOLD  = 0.70   # F1 < 70% on test = underfit risk
cp_threshold        = 0.70

if max_gap > OVERFIT_THRESHOLD:
    verdict = "OVERFIT RISK — model memorises training data"
elif bot_test < UNDERFIT_THRESHOLD or avg_cp < cp_threshold:
    verdict = "UNDERFIT RISK — model too simple to generalise"
else:
    verdict = "WELL-FITTED — good generalisation, no significant gap"

print(f"\n  >>> {verdict}")
