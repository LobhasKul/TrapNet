"""Track 2: Visual Problem & Model Evaluation — Modality Ablation, Visual Degradation, & Mutation Audit.

Produces:
  - results/track2_ablation_and_stress.json
  - results/track2_ablation_chart.png
  - results/track2_degradation_chart.png
"""

from __future__ import annotations

import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from rapidfuzz import fuzz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from trapnet.pipeline import TrapNetModel
from trapnet.vision_ocr import parse_screenshot

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "TrapNet_Dataset"
RESULTS_DIR = ROOT / "results"


def _eval_subset(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> dict[str, float]:
    scaler = StandardScaler()
    X_trs = scaler.fit_transform(X_tr)
    X_tes = scaler.transform(X_te)
    clf = LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced", random_state=42)
    clf.fit(X_trs, y_tr)
    pred = clf.predict(X_tes)
    return {
        "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
    }


def run_modality_ablation(model: TrapNetModel) -> dict[str, Any]:
    """Compare Vision-only vs NLP-only vs Graph-only vs Full Multimodal Fusion on held-out test split."""
    preds = model.predict_dataset(DATASET_DIR)
    ds = preds["dataset"]
    go = preds["graph_out"]
    nf = go["node_features"]  # 21-d node features (see graph_engine.py)
    acc_df = pd.DataFrame(preds["account_predictions"])

    train_mask = (acc_df["split"] == "train").to_numpy()
    test_mask = (acc_df["split"] == "test").to_numpy()
    y_bot = acc_df["true_is_bot"].to_numpy()

    # Feature index groups in nf (21-d):
    # Graph/Temporal topology: 0..14 and 20
    # Vision (avatar_max_sim, avatar_reuse_deg): 15, 16
    # NLP (mean_c_score, max_c_score, mean_c_sim): 17, 18, 19
    vision_cols = [15, 16]
    nlp_cols = [17, 18, 19]
    graph_cols = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 20]

    res_vision = _eval_subset(nf[train_mask][:, vision_cols], y_bot[train_mask], nf[test_mask][:, vision_cols], y_bot[test_mask])
    res_nlp = _eval_subset(nf[train_mask][:, nlp_cols], y_bot[train_mask], nf[test_mask][:, nlp_cols], y_bot[test_mask])
    res_graph = _eval_subset(nf[train_mask][:, graph_cols], y_bot[train_mask], nf[test_mask][:, graph_cols], y_bot[test_mask])

    y_te_true = y_bot[test_mask]
    y_te_fused = acc_df.loc[test_mask, "predicted_is_bot"].to_numpy()
    res_fused = {
        "precision": round(float(precision_score(y_te_true, y_te_fused, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te_true, y_te_fused, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te_true, y_te_fused, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_te_true, y_te_fused)), 4),
    }

    return {
        "test_accounts_count": int(test_mask.sum()),
        "test_bot_count": int(y_te_true.sum()),
        "vision_only": res_vision,
        "nlp_only": res_nlp,
        "graph_only": res_graph,
        "multimodal_fusion": res_fused,
    }


def run_visual_degradation_stress_test(model: TrapNetModel) -> list[dict[str, Any]]:
    """Measure OCR extraction & avatar similarity resilience across synthetic visual degradation tiers."""
    anns = json.loads((DATASET_DIR / "annotations.json").read_text(encoding="utf-8"))
    test_posts = [a for a in anns if a.get("split") == "test" and a.get("type") == "post_comments"][:5]

    # Reference avatars for similarity degradation measurement
    acc_df = pd.read_csv(DATASET_DIR / "accounts.csv", keep_default_na=False)
    sample_avs = [
        Image.open(DATASET_DIR / af).convert("RGB")
        for af in acc_df["avatar_file"].head(20)
        if (DATASET_DIR / af).exists()
    ]
    base_av_embs = model.avatar_encoder.encode_batch(sample_avs)

    tiers = [
        {"name": "Baseline (Dataset Aug)", "scale": 1.0, "blur": 0.0, "jpeg_q": None},
        {"name": "Moderate Degradation (0.8x, Blur 0.9, Q60)", "scale": 0.80, "blur": 0.9, "jpeg_q": 60},
        {"name": "Severe Degradation (0.6x, Blur 1.6, Q35)", "scale": 0.60, "blur": 1.6, "jpeg_q": 35},
    ]

    results = []
    for tier in tiers:
        recalls, text_sims = [], []
        for item in test_posts:
            im = Image.open(DATASET_DIR / item["file"]).convert("RGB")
            if tier["scale"] != 1.0:
                im = im.resize((int(im.width * tier["scale"]), int(im.height * tier["scale"])), Image.LANCZOS)
            if tier["blur"] > 0:
                im = im.filter(ImageFilter.GaussianBlur(tier["blur"]))
            if tier["jpeg_q"] is not None:
                buf = BytesIO()
                im.save(buf, format="JPEG", quality=tier["jpeg_q"])
                buf.seek(0)
                im = Image.open(buf).convert("RGB")

            parsed = parse_screenshot(im)
            gt_comments = [e for e in item["elements"] if e["kind"] == "comment"]
            matched = 0
            for c_el in gt_comments:
                gt_txt = c_el["text"].lower()
                best_t = max((fuzz.ratio(gt_txt, pc.text.lower()) / 100.0 for pc in parsed.comments), default=0.0)
                text_sims.append(best_t)
                if best_t >= 0.72:
                    matched += 1
            recalls.append(matched / max(1, len(gt_comments)))

        # Avatar similarity retention under same visual distortion
        deg_avs = []
        for av in sample_avs:
            im = av.copy()
            if tier["scale"] != 1.0:
                sz = max(16, int(im.width * tier["scale"]))
                im = im.resize((sz, sz), Image.LANCZOS)
            if tier["blur"] > 0:
                im = im.filter(ImageFilter.GaussianBlur(tier["blur"]))
            if tier["jpeg_q"] is not None:
                buf = BytesIO()
                im.save(buf, format="JPEG", quality=tier["jpeg_q"])
                buf.seek(0)
                im = Image.open(buf).convert("RGB")
            deg_avs.append(im)
        deg_embs = model.avatar_encoder.encode_batch(deg_avs)
        av_cos = float(np.mean(np.sum(base_av_embs * deg_embs, axis=1)))

        results.append({
            "tier": tier["name"],
            "ocr_comment_recall": round(float(np.mean(recalls)) if recalls else 0.0, 4),
            "ocr_text_similarity": round(float(np.mean(text_sims)) if text_sims else 0.0, 4),
            "avatar_embedding_cosine": round(av_cos, 4),
        })
    return results


def run_mutation_sanity_check(model: TrapNetModel) -> dict[str, Any]:
    """Mutation test: verify evaluator detects corrupted predictions (random/inverted labels)."""
    from trapnet.evaluate import evaluate_predictions

    preds = model.predict_dataset(DATASET_DIR)
    clean_rep = evaluate_predictions(preds)

    # Mutate: invert predicted bot labels & zero out impersonators
    mutated = {
        **preds,
        "account_predictions": [
            {**r, "predicted_is_bot": 1 - int(r["predicted_is_bot"])}
            for r in preds["account_predictions"]
        ],
        "impersonators": [],
        "bridges": [],
        "predicted_coordinated_count": len(preds["account_predictions"]) - preds["predicted_coordinated_count"],
    }
    mut_rep = evaluate_predictions(mutated)
    return {
        "clean_bot_f1": clean_rep["cluster_detection"]["overall_bot_accounts"]["f1"],
        "mutated_inverted_bot_f1": mut_rep["cluster_detection"]["overall_bot_accounts"]["f1"],
        "clean_impersonation_f1": clean_rep["impersonation_detection"]["pair_f1"],
        "mutated_empty_impersonation_f1": mut_rep["impersonation_detection"]["pair_f1"],
        "mutation_caught": mut_rep["cluster_detection"]["overall_bot_accounts"]["f1"] < 0.25,
    }


def save_track2_charts(ablation: dict[str, Any], degradation: list[dict[str, Any]]) -> None:
    plt.style.use("dark_background")

    # 1) Modality Ablation Bar Chart
    modes = ["vision_only", "nlp_only", "graph_only", "multimodal_fusion"]
    labels = ["Vision Only\n(Avatar)", "NLP Only\n(Comments)", "Graph Only\n(Topology)", "Multimodal\nFusion"]
    f1s = [ablation[m]["f1"] * 100 for m in modes]
    precs = [ablation[m]["precision"] * 100 for m in modes]
    recs = [ablation[m]["recall"] * 100 for m in modes]

    x = np.arange(len(modes))
    w = 0.25
    plt.figure(figsize=(8.4, 4.5), dpi=140)
    plt.bar(x - w, precs, width=w, label="Precision (%)", color="#38bdf8")
    plt.bar(x, recs, width=w, label="Recall (%)", color="#818cf8")
    plt.bar(x + w, f1s, width=w, label="F1 Score (%)", color="#10b981")
    for xi, fv in zip(x, f1s):
        plt.annotate(f"{fv:.1f}%", (xi + w, fv + 2.0), ha="center", fontsize=8.5, color="#10b981", fontweight="bold")
    plt.xticks(x, labels, fontsize=9)
    plt.ylim(0, 115)
    plt.ylabel("Score (%)")
    plt.title("Track 2 Modality Ablation (Held-Out Test Split Accounts)", fontsize=11.5)
    plt.grid(axis="y", alpha=0.2)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "track2_ablation_chart.png", facecolor="#080d0e")
    plt.close()

    # 2) Visual Degradation Stress Curve
    t_labels = [d["tier"].split("(")[0].strip() for d in degradation]
    ocr_rec = [d["ocr_comment_recall"] * 100 for d in degradation]
    ocr_sim = [d["ocr_text_similarity"] * 100 for d in degradation]
    av_cos = [d["avatar_embedding_cosine"] * 100 for d in degradation]

    x2 = np.arange(len(degradation))
    plt.figure(figsize=(8.2, 4.4), dpi=140)
    plt.plot(x2, ocr_rec, marker="o", linewidth=2.4, color="#f43f5e", label="OCR Comment Recall (%)")
    plt.plot(x2, ocr_sim, marker="s", linewidth=2.2, color="#38bdf8", label="OCR Text Similarity (%)")
    plt.plot(x2, av_cos, marker="^", linewidth=2.4, color="#2dd4bf", label="Avatar CNN Cosine Retention (%)")
    plt.xticks(x2, t_labels, fontsize=9.5)
    plt.ylim(0, 112)
    plt.ylabel("Score (%)")
    plt.title("Track 2 Visual Degradation Stress Test (Downscale + Blur + JPEG)", fontsize=11.5)
    plt.grid(alpha=0.2)
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "track2_degradation_chart.png", facecolor="#080d0e")
    plt.close()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model = TrapNetModel.load(ROOT / "models")

    print("[1/3] Running Modality Ablation on held-out test split...")
    ablation = run_modality_ablation(model)
    print("  Ablation:", ablation)

    print("[2/3] Running Visual Degradation Stress Test on test screenshots & avatars...")
    degradation = run_visual_degradation_stress_test(model)
    print("  Degradation:", degradation)

    print("[3/3] Running Mutation Sanity Check on evaluation harness...")
    mutation = run_mutation_sanity_check(model)
    print("  Mutation check:", mutation)

    payload = {
        "modality_ablation": ablation,
        "visual_degradation_stress_test": degradation,
        "mutation_sanity_check": mutation,
    }
    out_path = RESULTS_DIR / "track2_ablation_and_stress.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_track2_charts(ablation, degradation)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
