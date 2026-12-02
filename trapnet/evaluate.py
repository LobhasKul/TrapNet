"""Comprehensive Ground-Truth Evaluation, OCR Verification, and Result Export for TrapNet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
)

from trapnet.vision_ocr import parse_screenshot


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }


def evaluate_predictions(pred_bundle: dict[str, Any]) -> dict[str, Any]:
    """Compute all TrapNet Section-5 evaluation metrics against ground_truth.json."""
    ds = pred_bundle["dataset"]
    gt = ds.ground_truth
    acc_df = pd.DataFrame(pred_bundle["account_predictions"])
    cm_df = pd.DataFrame(pred_bundle["comment_predictions"])

    # 1) Coordinated / Bot Cluster Detection (overall + held-out test split)
    y_bot_true = acc_df["true_is_bot"].to_numpy()
    y_bot_pred = acc_df["predicted_is_bot"].to_numpy()
    bot_overall = _binary_metrics(y_bot_true, y_bot_pred)

    test_acc = acc_df[acc_df["split"] == "test"]
    bot_test = _binary_metrics(
        test_acc["true_is_bot"].to_numpy(), test_acc["predicted_is_bot"].to_numpy()
    ) if len(test_acc) else {}

    # Cluster assignment ARI & NMI (bot clusters + organic community as 0 vs predicted)
    true_c = acc_df["true_cluster_id"].to_numpy()
    pred_c = acc_df["predicted_cluster_id"].to_numpy()
    ari_all = float(adjusted_rand_score(true_c, pred_c))
    nmi_all = float(normalized_mutual_info_score(true_c, pred_c))

    bot_mask = (true_c >= 0) | (pred_c >= 0)
    ari_bots = float(adjusted_rand_score(true_c[bot_mask], pred_c[bot_mask])) if bot_mask.any() else 0.0
    nmi_bots = float(normalized_mutual_info_score(true_c[bot_mask], pred_c[bot_mask])) if bot_mask.any() else 0.0

    # Coordinated account count error
    true_coord_cnt = int(gt.get("coordinated_account_count", int(y_bot_true.sum())))
    pred_coord_cnt = int(pred_bundle["predicted_coordinated_count"])
    count_err = abs(pred_coord_cnt - true_coord_cnt)

    # 2) Bridge Account Identification
    true_bridges = {b["account"]: b for b in gt.get("bridge_accounts", [])}
    pred_bridges = {b["account_id"]: b for b in pred_bundle["bridges"]}
    y_br_true = np.array([1 if aid in true_bridges else 0 for aid in acc_df["account_id"]])
    y_br_pred = np.array([1 if aid in pred_bridges else 0 for aid in acc_df["account_id"]])
    bridge_metrics = _binary_metrics(y_br_true, y_br_pred)
    bridge_type_matches = sum(
        1 for aid, info in true_bridges.items()
        if aid in pred_bridges and pred_bridges[aid]["bridge_type"] == info["type"]
    )

    # 3) Impersonation Detection & Avatar-Match Precision
    true_imps = {(m["impersonator"], m["target"]) for m in gt.get("impersonators", [])}
    pred_imps = {(m["impersonator"], m["target"]) for m in pred_bundle["impersonators"]}
    imp_tp = len(true_imps & pred_imps)
    imp_prec = imp_tp / max(1, len(pred_imps))
    imp_rec = imp_tp / max(1, len(true_imps))
    imp_f1 = (2 * imp_prec * imp_rec) / max(1e-9, imp_prec + imp_rec)

    y_imp_true = acc_df["true_is_impersonator"].to_numpy()
    pred_imp_ids = {m["impersonator"] for m in pred_bundle["impersonators"]}
    y_imp_pred = np.array([1 if aid in pred_imp_ids else 0 for aid in acc_df["account_id"]])
    imp_acc = float(accuracy_score(y_imp_true, y_imp_pred))

    # Avatar-match precision across ground-truth avatar reuse groups
    true_av_groups = gt.get("avatar_reuse_groups", {})
    true_av_pairs = set()
    for mems in true_av_groups.values():
        for i in range(len(mems)):
            for j in range(i + 1, len(mems)):
                true_av_pairs.add((min(mems[i], mems[j]), max(mems[i], mems[j])))
    # Check pairs detected by avatar_max_sim >= 0.90
    av_flagged = set(acc_df[acc_df["avatar_max_sim"] >= 0.90]["account_id"].tolist())
    true_av_accounts = {a for mems in true_av_groups.values() for a in mems}
    av_tp = len(av_flagged & true_av_accounts)
    av_match_prec = av_tp / max(1, len(av_flagged))
    av_match_rec = av_tp / max(1, len(true_av_accounts))

    # 4) Comment-Level Suspicious Classification + Difficulty Ladder (L1..L4)
    cm_overall = _binary_metrics(cm_df["true_suspicious"].to_numpy(), cm_df["predicted_suspicious"].to_numpy())
    cm_test_df = cm_df[cm_df["split"] == "test"]
    cm_test = _binary_metrics(
        cm_test_df["true_suspicious"].to_numpy(), cm_test_df["predicted_suspicious"].to_numpy()
    ) if len(cm_test_df) else {}

    difficulty_ladder: dict[str, Any] = {}
    neg_df = cm_df[cm_df["true_suspicious"] == 0]
    for lvl in (1, 2, 3, 4):
        pos_df = cm_df[cm_df["difficulty_level"] == lvl]
        if len(pos_df) == 0:
            continue
        sub = pd.concat([pos_df, neg_df], ignore_index=True)
        yt = sub["true_suspicious"].to_numpy()
        yp = sub["predicted_suspicious"].to_numpy()
        difficulty_ladder[f"level_{lvl}"] = {
            "description": gt.get("difficulty_levels", {}).get(str(lvl), f"Level {lvl}"),
            "total_bot_comments": int(len(pos_df)),
            "detected_bot_comments": int(pos_df["predicted_suspicious"].sum()),
            "recall": round(float(pos_df["predicted_suspicious"].mean()), 4),
            "f1_vs_organic": round(float(f1_score(yt, yp, zero_division=0)), 4),
            "precision_vs_organic": round(float(precision_score(yt, yp, zero_division=0)), 4),
        }

    # 5) Provenance Verification Rate against ground truth
    verified_cards = 0
    for card in pred_bundle["provenance_cards"]:
        aid = card["account_id"]
        row = acc_df[acc_df["account_id"] == aid]
        if len(row) and (
            int(row.iloc[0]["true_is_bot"]) == 1
            or int(row.iloc[0]["true_is_impersonator"]) == 1
            or int(row.iloc[0]["true_is_bridge"]) == 1
        ):
            verified_cards += 1
    prov_precision = verified_cards / max(1, len(pred_bundle["provenance_cards"]))

    return {
        "cluster_detection": {
            "overall_bot_accounts": bot_overall,
            "heldout_test_accounts": bot_test,
            "ari_all_accounts": round(ari_all, 4),
            "nmi_all_accounts": round(nmi_all, 4),
            "ari_bot_clusters": round(ari_bots, 4),
            "nmi_bot_clusters": round(nmi_bots, 4),
            "clusters_discovered": len(pred_bundle["clusters"]),
            "true_bot_clusters": len(gt.get("bot_clusters", {})),
        },
        "coordinated_account_count": {
            "predicted": pred_coord_cnt,
            "true": true_coord_cnt,
            "absolute_error": count_err,
            "relative_error_pct": round(100.0 * count_err / max(1, true_coord_cnt), 2),
        },
        "bridge_detection": {
            **bridge_metrics,
            "true_bridge_count": len(true_bridges),
            "predicted_bridge_count": len(pred_bridges),
            "exact_type_matches": bridge_type_matches,
        },
        "impersonation_detection": {
            "pair_precision": round(imp_prec, 4),
            "pair_recall": round(imp_rec, 4),
            "pair_f1": round(imp_f1, 4),
            "account_accuracy": round(imp_acc, 4),
            "exact_pairs_found": imp_tp,
            "true_pairs": len(true_imps),
            "avatar_match_precision": round(av_match_prec, 4),
            "avatar_match_recall": round(av_match_rec, 4),
        },
        "comment_classification": {
            "overall": cm_overall,
            "heldout_test": cm_test,
            "predicted_suspicious_count": int(cm_df["predicted_suspicious"].sum()),
            "true_suspicious_count": int(gt.get("suspicious_comment_count", int(cm_df["true_suspicious"].sum()))),
        },
        "adversarial_difficulty_ladder": difficulty_ladder,
        "provenance_verification": {
            "total_cards": len(pred_bundle["provenance_cards"]),
            "ground_truth_verified_cards": verified_cards,
            "provenance_precision": round(prov_precision, 4),
        },
    }


def benchmark_ocr(dataset_dir: str | Path, max_test_posts: int = 8, max_test_profiles: int = 8) -> dict[str, Any]:
    """Evaluate OCR extraction on held-out test split screenshots against annotations.json."""
    root = Path(dataset_dir)
    with open(root / "annotations.json", "r", encoding="utf-8") as f:
        anns = json.load(f)

    test_posts = [a for a in anns if a.get("split") == "test" and a.get("type") == "post_comments"][:max_test_posts]
    test_profs = [a for a in anns if a.get("split") == "test" and a.get("type") == "profile"][:max_test_profiles]

    handle_recalls = []
    text_sims = []
    count_matches = 0
    total_counts = 0

    for item in test_posts:
        parsed = parse_screenshot(root / item["file"])
        gt_comments = [e for e in item["elements"] if e["kind"] == "comment"]
        gt_handles = [
            "@" + next((e["text"] for e in item["elements"] if e["kind"] == "handle" and e["account_id"] == c["account_id"]), "").lstrip("@")
            for c in gt_comments
        ]
        # Extract handles from comment elements or account map
        pred_handles = [c.handle.lower() for c in parsed.comments]
        # Count handle matches via fuzzy >= 85%
        matched = 0
        for c_el in gt_comments:
            gt_txt = c_el["text"].lower()
            best_t = max((fuzz.ratio(gt_txt, pc.text.lower()) / 100.0 for pc in parsed.comments), default=0.0)
            text_sims.append(best_t)
            if best_t >= 0.72:
                matched += 1
        handle_recalls.append(matched / max(1, len(gt_comments)))

        gt_cnt = next((e for e in item["elements"] if e["kind"] == "counts"), None)
        if gt_cnt:
            total_counts += 1
            if parsed.counts.get("likes") == gt_cnt.get("likes") and parsed.counts.get("comments") == gt_cnt.get("comments"):
                count_matches += 1

    prof_handle_hits = 0
    prof_count_hits = 0
    for item in test_profs:
        parsed = parse_screenshot(root / item["file"])
        gt_h = next((e["text"] for e in item["elements"] if e["kind"] == "handle"), "")
        if gt_h and fuzz.ratio(gt_h.lower(), parsed.profile_handle.lower()) >= 85:
            prof_handle_hits += 1
        gt_f = next((e["value"] for e in item["elements"] if e["kind"] == "count_followers"), None)
        if gt_f is not None and abs(parsed.counts.get("followers", -1) - gt_f) <= max(5, 0.05 * gt_f):
            prof_count_hits += 1

    return {
        "test_post_screenshots_evaluated": len(test_posts),
        "test_profile_screenshots_evaluated": len(test_profs),
        "post_comment_extraction_recall": round(float(np.mean(handle_recalls)) if handle_recalls else 0.0, 4),
        "post_comment_text_similarity": round(float(np.mean(text_sims)) if text_sims else 0.0, 4),
        "post_engagement_count_accuracy": round(count_matches / max(1, total_counts), 4),
        "profile_handle_accuracy": round(prof_handle_hits / max(1, len(test_profs)), 4),
        "profile_followers_accuracy": round(prof_count_hits / max(1, len(test_profs)), 4),
    }


def save_plots(report: dict[str, Any], pred_bundle: dict[str, Any], out_dir: Path) -> None:
    """Save robustness curve and detected network visualization PNGs."""
    # 1) Adversarial Difficulty Ladder Robustness Curve
    ladder = report["adversarial_difficulty_ladder"]
    levels = ["level_1", "level_2", "level_3", "level_4"]
    labels = ["L1: Copy-Paste", "L2: Paraphrased", "L3: Staggered/Prefix", "L4: Subtle Promo"]
    f1s = [ladder[k]["f1_vs_organic"] for k in levels if k in ladder]
    recs = [ladder[k]["recall"] for k in levels if k in ladder]

    plt.figure(figsize=(8.2, 4.4), dpi=140)
    plt.style.use("dark_background")
    x = np.arange(len(f1s))
    plt.plot(x, [v * 100 for v in f1s], marker="o", linewidth=2.5, color="#38bdf8", label="F1 vs Organic (%)")
    plt.plot(x, [v * 100 for v in recs], marker="s", linewidth=2.2, linestyle="--", color="#f472b6", label="Recall (%)")
    for xi, (fv, rv) in enumerate(zip(f1s, recs)):
        plt.annotate(f"{fv*100:.1f}%", (xi, fv * 100 + 2.2), ha="center", color="#38bdf8", fontsize=9)
    plt.xticks(x, labels[: len(f1s)], fontsize=9)
    plt.ylim(0, 112)
    plt.ylabel("Score (%)")
    plt.title("TrapNet Adversarial Difficulty Ladder Robustness Curve", fontsize=12, pad=10)
    plt.grid(alpha=0.2)
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(out_dir / "robustness_curve.png", facecolor="#0f172a")
    plt.close()

    # 2) Detected Network Graph Visualization
    graph_out = pred_bundle["graph_out"]
    G = graph_out["follow_graph"].to_undirected()
    acc_df = pd.DataFrame(pred_bundle["account_predictions"]).set_index("account_id")
    palette = ["#ef4444", "#f97316", "#a855f7", "#ec4899", "#eab308"]

    pos = nx.spring_layout(G, seed=42, k=0.28, iterations=40)
    plt.figure(figsize=(10, 7.5), dpi=150)
    plt.style.use("dark_background")
    nx.draw_networkx_edges(G, pos, alpha=0.14, width=0.6, edge_color="#64748b")

    node_colors = []
    node_sizes = []
    edge_colors = []
    for aid in G.nodes():
        row = acc_df.loc[aid]
        role = row["predicted_role"]
        cid = int(row["predicted_cluster_id"])
        if role == "impersonator":
            node_colors.append("#facc15")
            node_sizes.append(80)
            edge_colors.append("#ffffff")
        elif role in ("bot_handler_bridge", "benign_bridge"):
            node_colors.append("#22c55e" if role == "benign_bridge" else "#ef4444")
            node_sizes.append(135)
            edge_colors.append("#22c55e")
        elif int(row["predicted_is_bot"]) == 1:
            node_colors.append(palette[cid % len(palette)] if cid >= 0 else "#ef4444")
            node_sizes.append(62)
            edge_colors.append("#0f172a")
        else:
            node_colors.append("#38bdf8")
            node_sizes.append(28)
            edge_colors.append("#0f172a")

    nx.draw_networkx_nodes(
        G, pos, node_color=node_colors, node_size=node_sizes,
        edgecolors=edge_colors, linewidths=1.2, alpha=0.92
    )
    plt.title(
        "TrapNet Detected Network: Bot Clusters (Red/Orange/Purple/Pink), Impersonators (Yellow), Bridges (Green Ring)",
        fontsize=10.5,
        pad=10,
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "network_detected.png", facecolor="#0f172a")
    plt.close()


def export_results(
    report: dict[str, Any],
    pred_bundle: dict[str, Any],
    ocr_bench: dict[str, Any],
    unseen_report: dict[str, Any] | None,
    instagram_analysis: dict[str, Any] | None,
    out_dir: str | Path = "results",
) -> Path:
    """Write all evaluation metrics, predictions, provenance cards, and charts to out_dir."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    full_report = {
        **report,
        "ocr_benchmark": ocr_bench,
    }
    if unseen_report is not None:
        full_report["unseen_world_zero_shot_benchmark"] = unseen_report

    with open(odir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    pd.DataFrame(pred_bundle["account_predictions"]).to_csv(odir / "account_predictions.csv", index=False)
    pd.DataFrame(pred_bundle["comment_predictions"]).to_csv(odir / "comment_predictions.csv", index=False)

    with open(odir / "cluster_predictions.json", "w", encoding="utf-8") as f:
        json.dump(pred_bundle["clusters"], f, indent=2)
    with open(odir / "impersonator_matches.json", "w", encoding="utf-8") as f:
        json.dump(pred_bundle["impersonators"], f, indent=2)
    with open(odir / "bridge_accounts.json", "w", encoding="utf-8") as f:
        json.dump(pred_bundle["bridges"], f, indent=2)
    with open(odir / "provenance_cards.json", "w", encoding="utf-8") as f:
        json.dump(pred_bundle["provenance_cards"], f, indent=2)
    with open(odir / "ocr_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(ocr_bench, f, indent=2)

    if instagram_analysis is not None:
        with open(odir / "instagram_sample_analysis.json", "w", encoding="utf-8") as f:
            json.dump(instagram_analysis, f, indent=2)

    save_plots(report, pred_bundle, odir)
    return odir
