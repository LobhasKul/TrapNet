"""Train TrapNet multimodal pipeline, evaluate against ground truth, test unseen world, and export results."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from trapnet.evaluate import benchmark_ocr, evaluate_predictions, export_results
from trapnet.pipeline import TrapNetModel


def main() -> None:
    root = Path(__file__).resolve().parent
    dataset_dir = root / "TrapNet_Dataset"
    models_dir = root / "models"
    results_dir = root / "results"
    unseen_dir = results_dir / "_unseen_world_seed99"

    print("[1/5] Training TrapNet Multimodal Pipeline (Avatar CNN + NLP + GraphSAGE GNN + Fusion)...")
    model = TrapNetModel(use_sbert=True)
    train_info = model.fit(dataset_dir=dataset_dir, models_dir=models_dir)
    print("  Train info:", train_info)

    print("[2/5] Evaluating on TrapNet_Dataset against ground_truth.json...")
    preds = model.predict_dataset(dataset_dir=dataset_dir)
    report = evaluate_predictions(preds)

    print("[3/5] Running OCR & layout extraction benchmark on held-out test screenshots...")
    ocr_bench = benchmark_ocr(dataset_dir=dataset_dir, max_test_posts=8, max_test_profiles=8)

    print("[4/5] Generating unseen synthetic world (seed=99) for zero-shot generalization test...")
    unseen_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, str(dataset_dir / "generate.py"), "--scale", "1", "--variants", "2", "--seed", "99", "--out", str(unseen_dir)],
        check=True,
    )
    unseen_preds = model.predict_dataset(dataset_dir=unseen_dir)
    unseen_report = evaluate_predictions(unseen_preds)

    print("[5/5] Running Screenshot-to-Graph Reconstruction on shared Instagram sample screenshots...")
    ig_files = sorted((root / "sample_screenshots").glob("instagram_notifications_*.jpg"))
    ig_analysis = model.analyze_screenshots(ig_files, [p.name for p in ig_files]) if ig_files else None

    export_results(
        report=report,
        pred_bundle=preds,
        ocr_bench=ocr_bench,
        unseen_report=unseen_report,
        instagram_analysis=ig_analysis,
        out_dir=results_dir,
    )

    print("\n=== TRAPNET BENCHMARK SUMMARY ===")
    print("Cluster detection (overall):", report["cluster_detection"]["overall_bot_accounts"])
    print("Cluster detection (held-out test):", report["cluster_detection"]["heldout_test_accounts"])
    print("Cluster ARI/NMI (bots):", report["cluster_detection"]["ari_bot_clusters"], report["cluster_detection"]["nmi_bot_clusters"])
    print("Coordinated count:", report["coordinated_account_count"])
    print("Bridge detection:", report["bridge_detection"])
    print("Impersonation detection:", report["impersonation_detection"])
    print("Comment F1 (overall / test):", report["comment_classification"]["overall"]["f1"], "/", report["comment_classification"]["heldout_test"].get("f1"))
    print("Difficulty ladder:", {k: v["f1_vs_organic"] for k, v in report["adversarial_difficulty_ladder"].items()})
    print("OCR benchmark:", ocr_bench)
    print("Unseen world (seed=99) bot F1 / comment F1:",
          unseen_report["cluster_detection"]["overall_bot_accounts"]["f1"],
          unseen_report["comment_classification"]["overall"]["f1"])
    if ig_analysis:
        print("Instagram shared screenshots summary:", ig_analysis["summary"])


if __name__ == "__main__":
    main()
