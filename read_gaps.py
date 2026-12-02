import json
r  = json.load(open("results/evaluation_report.json"))
cp = json.load(open("results/cross_platform_benchmark.json"))
ab = json.load(open("results/track2_ablation_and_stress.json"))

ocr = r["ocr_benchmark"]
print("--- OCR GAPS ---")
for k, v in ocr.items():
    if isinstance(v, float):
        print(f"  {k}: {v:.4f}")

print("\n--- CROSS-PLATFORM ---")
for plat, v in cp.items():
    print(f"  {v['platform']:12s}  F1={v['f1']:.4f}  P={v['precision']:.4f}  R={v['recall']:.4f}  extracted={v['comments_extracted']}/{v['true_comments']}")

print("\n--- VISUAL DEGRADATION ---")
for t in ab["visual_degradation_stress_test"]:
    print(f"  {t['tier']}")
    print(f"    ocr_recall={t['ocr_comment_recall']}  text_sim={t['ocr_text_similarity']}  avatar={t['avatar_embedding_cosine']}")

uw = r["unseen_world_zero_shot_benchmark"]
print("\n--- UNSEEN WORLD ---")
cm = uw["comment_classification"]["overall"]
print(f"  F1={cm['f1']}  prec={cm['precision']}  rec={cm['recall']}")
for k, v in uw["adversarial_difficulty_ladder"].items():
    print(f"  {k}: f1={v['f1_vs_organic']}  prec={v['precision_vs_organic']}  recall={v['recall']}")
