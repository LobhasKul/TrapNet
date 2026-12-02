"""End-to-end TrapNet training, platform inference, and Screenshot-to-Graph Reconstruction pipeline."""

from __future__ import annotations

import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from trapnet.data_loader import TrapNetDataset, load_dataset
from trapnet.fusion_model import (
    MultimodalFusionDetector,
    build_provenance_cards,
    detect_bridges,
    detect_impersonators,
    discover_coordinated_clusters,
)
from trapnet.graph_engine import (
    CoordinationGNN,
    _normalize_adj_matrix,
    compute_graph_and_temporal_features,
    train_gnn,
)
from trapnet.nlp_engine import NLPEngine, handle_similarity
from trapnet.vision_ocr import AvatarEncoder, ParsedScreenshot, parse_screenshot


def _build_text_sim_pairs(
    author_ids: list[str],
    sim_mat: np.ndarray,
    threshold: float = 0.80,
) -> list[tuple[str, str, float]]:
    """Build cross-account text similarity pairs from comment similarity matrix."""
    n = len(author_ids)
    if n == 0 or sim_mat.size == 0:
        return []
    pair_best: dict[tuple[str, str], float] = {}
    rows, cols = np.where(sim_mat >= threshold)
    for i, j in zip(rows, cols):
        if i >= j:
            continue
        u, v = author_ids[i], author_ids[j]
        if u == v:
            continue
        key = (min(u, v), max(u, v))
        s = float(sim_mat[i, j])
        if s > pair_best.get(key, 0.0):
            pair_best[key] = s
    return [(u, v, s) for (u, v), s in pair_best.items()]


class TrapNetModel:
    """Complete Multimodal Coordinated Inauthentic Behavior Detection Pipeline."""

    def __init__(self, use_sbert: bool = True) -> None:
        self.avatar_encoder = AvatarEncoder()
        self.nlp = NLPEngine(use_sbert=use_sbert)
        self.gnn: CoordinationGNN | None = None
        self.gnn_norm_mean: np.ndarray | None = None
        self.gnn_norm_std: np.ndarray | None = None
        self.fusion = MultimodalFusionDetector()
        self.ref_handles: list[str] = []
        self.ref_account_ids: list[str] = []
        self.ref_display_names: list[str] = []
        self.ref_followers: np.ndarray = np.zeros(0, dtype=np.float32)
        self.ref_avatar_embs: np.ndarray | None = None
        self.ref_comment_texts: list[str] = []
        self.ref_comment_embs: np.ndarray | None = None
        self.ref_comment_labels: np.ndarray | None = None

    def fit(
        self,
        dataset_dir: str | Path = "TrapNet_Dataset",
        models_dir: str | Path = "models",
    ) -> dict[str, Any]:
        """Train Avatar CNN, NLP comment classifier, GraphSAGE GNN, and Multimodal Fusion."""
        ds = load_dataset(dataset_dir)
        mdir = Path(models_dir)
        mdir.mkdir(parents=True, exist_ok=True)

        # 1) Train AvatarEncoder strictly on train split account avatars
        acc_df = ds.accounts
        account_ids = acc_df["account_id"].tolist()
        handles = acc_df["handle"].tolist()
        display_names = acc_df["display_name"].tolist()
        followers = acc_df["followers"].to_numpy(dtype=np.float32)

        train_acc_mask = np.array(
            [ds.account_splits[aid] == "train" for aid in account_ids], dtype=bool
        )
        val_acc_mask = np.array(
            [ds.account_splits[aid] == "val" for aid in account_ids], dtype=bool
        )

        train_av_paths = [
            ds.root / af
            for aid, af in zip(account_ids, acc_df["avatar_file"])
            if ds.account_splits[aid] == "train" and (ds.root / af).exists()
        ]
        av_metrics = self.avatar_encoder.train_on_avatars(
            train_av_paths, epochs=18, batch_size=64, save_path=mdir / "avatar_cnn.pt"
        )

        avatar_imgs = [Image.open(ds.root / af).convert("RGB") for af in acc_df["avatar_file"]]
        avatar_embs = self.avatar_encoder.encode_batch(avatar_imgs)

        # 2) Train NLPEngine strictly on train split posts' comments
        cm_df = ds.comments
        handle_by_acc = dict(zip(account_ids, handles))
        cm_texts = cm_df["text"].tolist()
        cm_authors = cm_df["author_id"].tolist()
        cm_posts = cm_df["post_id"].tolist()
        cm_handles = [handle_by_acc.get(a, "") for a in cm_authors]
        cm_labels = cm_df["is_suspicious"].to_numpy(dtype=int)
        cm_train_mask = np.array(
            [ds.post_splits.get(pid, "train") == "train" for pid in cm_posts], dtype=bool
        )

        nlp_metrics = self.nlp.fit(
            cm_texts, cm_handles, cm_authors, cm_posts, cm_labels, cm_train_mask
        )
        cm_pred = self.nlp.predict_comments(cm_texts, cm_handles, cm_authors, cm_posts)
        cm_scores = cm_pred["scores"]
        cm_sim_feats = cm_pred["sim_feats"]
        cm_sim_mat = cm_pred["sim_mat"]

        comment_scores_by_acc: dict[str, list[float]] = defaultdict(list)
        comment_sim_by_acc: dict[str, list[float]] = defaultdict(list)
        for aid, sc, mx_sim in zip(cm_authors, cm_scores, cm_sim_feats[:, 0]):
            comment_scores_by_acc[aid].append(float(sc))
            comment_sim_by_acc[aid].append(float(mx_sim))

        text_sim_pairs = _build_text_sim_pairs(cm_authors, cm_sim_mat, threshold=0.80)

        # 3) Build multiplex graph + train GraphSAGE GNN strictly on train_acc_mask
        follow_edges = [
            (r["source"], r["target"])
            for _, r in ds.edges[ds.edges["type"] == "follow"].iterrows()
        ]
        ts_sec = (cm_df["ts_dt"] - cm_df["ts_dt"].min()).dt.total_seconds().to_numpy()
        reply_edges = list(zip(cm_authors, cm_posts, ts_sec.tolist()))

        ref_date = ds.events["ts_dt"].max() if len(ds.events) else cm_df["ts_dt"].max()
        join_dt = ds.accounts["join_date"].apply(lambda s: (ref_date - ds.posts["ts_dt"].min()).days if not s else 0)
        import pandas as pd
        join_age_days = (ref_date - pd.to_datetime(acc_df["join_date"])).dt.days.clip(lower=1).to_numpy(dtype=float)

        account_stats = {
            aid: {
                "followers": float(row["followers"]),
                "following": float(row["following"]),
                "posts_count": float(row["posts_count"]),
                "join_age_days": float(join_age_days[idx]),
            }
            for idx, (aid, (_, row)) in enumerate(zip(account_ids, acc_df.iterrows()))
        }

        graph_out = compute_graph_and_temporal_features(
            account_ids=account_ids,
            follow_edges=follow_edges,
            reply_edges=reply_edges,
            account_stats=account_stats,
            avatar_embs=avatar_embs,
            comment_scores_by_acc=comment_scores_by_acc,
            comment_sim_by_acc=comment_sim_by_acc,
            text_sim_pairs=text_sim_pairs,
        )

        y_bot = acc_df["is_bot"].to_numpy(dtype=int)
        self.gnn_norm_mean = graph_out["node_features"][train_acc_mask].mean(axis=0, keepdims=True)
        self.gnn_norm_std = graph_out["node_features"][train_acc_mask].std(axis=0, keepdims=True) + 1e-5

        gnn_model, gnn_probs, _, gnn_metrics = train_gnn(
            graph_out["node_features"],
            graph_out["adj_gnn"],
            y_bot,
            train_acc_mask,
            val_acc_mask,
            epochs=160,
        )
        self.gnn = gnn_model
        torch.save(self.gnn.state_dict(), mdir / "coordination_gnn.pt")

        # 4) Impersonation cross-modal features + Multimodal Fusion training
        _, imp_max_score = detect_impersonators(
            account_ids, handles, display_names, followers, avatar_embs
        )
        X_fusion = self.fusion.build_fusion_matrix(graph_out, gnn_probs, handles, imp_max_score)
        fusion_metrics = self.fusion.fit(X_fusion, y_bot, train_acc_mask, val_acc_mask)

        # Tune comment threshold on val split for optimal F1 — start at 0.40 to
        # avoid false positives on organic cross-platform content.
        cm_val_mask = np.array(
            [ds.post_splits.get(pid, "train") == "val" for pid in cm_posts], dtype=bool
        )
        if cm_val_mask.any() and cm_labels[cm_val_mask].sum() > 0:
            best_t, best_f1 = 0.50, -1.0
            yv = cm_labels[cm_val_mask]
            sv = cm_scores[cm_val_mask]
            for t in np.linspace(0.40, 0.80, 21):
                pr = (sv >= t).astype(int)
                tp = int(((pr == 1) & (yv == 1)).sum())
                fp = int(((pr == 1) & (yv == 0)).sum())
                fn = int(((pr == 0) & (yv == 1)).sum())
                f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
                if f1 > best_f1:
                    best_f1 = f1
                    best_t = float(t)
            self.fusion.comment_threshold = best_t

        # Cache reference platform profiles & comments for live screenshot matching
        self.ref_account_ids = account_ids
        self.ref_handles = handles
        self.ref_display_names = display_names
        self.ref_followers = followers
        self.ref_avatar_embs = avatar_embs
        self.ref_comment_texts = cm_texts
        self.ref_comment_embs = cm_pred["embs"]
        self.ref_comment_labels = cm_labels

        self.save(mdir / "trapnet_bundle.pkl")
        return {
            "avatar_cnn": av_metrics,
            "nlp": nlp_metrics,
            "gnn": gnn_metrics,
            "fusion": fusion_metrics,
            "comment_threshold": round(self.fusion.comment_threshold, 3),
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cached_sbert = self.nlp._sbert
        self.nlp._sbert = None
        try:
            payload = {
                "nlp": self.nlp,
                "fusion": self.fusion,
                "gnn_state": self.gnn.state_dict() if self.gnn is not None else None,
                "gnn_in_dim": int(self.gnn_norm_mean.shape[1]) if self.gnn_norm_mean is not None else 21,
                "gnn_norm_mean": self.gnn_norm_mean,
                "gnn_norm_std": self.gnn_norm_std,
                "ref_account_ids": self.ref_account_ids,
                "ref_handles": self.ref_handles,
                "ref_display_names": self.ref_display_names,
                "ref_followers": self.ref_followers,
                "ref_avatar_embs": self.ref_avatar_embs,
                "ref_comment_texts": self.ref_comment_texts,
                "ref_comment_embs": self.ref_comment_embs,
                "ref_comment_labels": self.ref_comment_labels,
            }
            with open(p, "wb") as f:
                pickle.dump(payload, f)
        finally:
            self.nlp._sbert = cached_sbert

    @classmethod
    def load(cls, models_dir: str | Path = "models") -> "TrapNetModel":
        mdir = Path(models_dir)
        with open(mdir / "trapnet_bundle.pkl", "rb") as f:
            payload = pickle.load(f)
        obj = cls(use_sbert=payload["nlp"].use_sbert)
        av_weights = mdir / "avatar_cnn.pt"
        if av_weights.exists():
            obj.avatar_encoder = AvatarEncoder(weights_path=av_weights)
        obj.nlp = payload["nlp"]
        obj.fusion = payload["fusion"]
        obj.gnn_norm_mean = payload["gnn_norm_mean"]
        obj.gnn_norm_std = payload["gnn_norm_std"]
        if payload["gnn_state"] is not None:
            obj.gnn = CoordinationGNN(in_dim=payload["gnn_in_dim"], hidden_dim=64, emb_dim=32)
            obj.gnn.load_state_dict(payload["gnn_state"])
            obj.gnn.eval()
        obj.ref_account_ids = payload.get("ref_account_ids", [])
        obj.ref_handles = payload.get("ref_handles", [])
        obj.ref_display_names = payload.get("ref_display_names", [])
        obj.ref_followers = payload.get("ref_followers", np.zeros(0, dtype=np.float32))
        obj.ref_avatar_embs = payload.get("ref_avatar_embs")
        obj.ref_comment_texts = payload.get("ref_comment_texts", [])
        obj.ref_comment_embs = payload.get("ref_comment_embs")
        obj.ref_comment_labels = payload.get("ref_comment_labels")
        return obj

    def _infer_gnn(self, node_features: np.ndarray, adj_gnn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.gnn is None or self.gnn_norm_mean is None or self.gnn_norm_std is None:
            return np.zeros(len(node_features), dtype=np.float32), np.zeros((len(node_features), 32), dtype=np.float32)
        X_norm = ((node_features - self.gnn_norm_mean) / self.gnn_norm_std).astype(np.float32)
        with torch.no_grad():
            logits, embs = self.gnn(torch.from_numpy(X_norm), _normalize_adj_matrix(adj_gnn))
            return torch.sigmoid(logits).numpy(), embs.numpy()

    def predict_dataset(self, dataset_dir: str | Path = "TrapNet_Dataset") -> dict[str, Any]:
        """Run full multimodal detection on a TrapNet dataset directory (inductive/no label leakage)."""
        import pandas as pd

        ds = load_dataset(dataset_dir)
        acc_df = ds.accounts
        cm_df = ds.comments

        account_ids = acc_df["account_id"].tolist()
        handles = acc_df["handle"].tolist()
        display_names = acc_df["display_name"].tolist()
        followers = acc_df["followers"].to_numpy(dtype=np.float32)

        avatar_imgs = [Image.open(ds.root / af).convert("RGB") for af in acc_df["avatar_file"]]
        avatar_embs = self.avatar_encoder.encode_batch(avatar_imgs)

        handle_by_acc = dict(zip(account_ids, handles))
        cm_texts = cm_df["text"].tolist()
        cm_authors = cm_df["author_id"].tolist()
        cm_posts = cm_df["post_id"].tolist()
        cm_handles = [handle_by_acc.get(a, "") for a in cm_authors]

        cm_pred = self.nlp.predict_comments(cm_texts, cm_handles, cm_authors, cm_posts)
        cm_scores = cm_pred["scores"]
        cm_sim_feats = cm_pred["sim_feats"]
        cm_sim_mat = cm_pred["sim_mat"]
        cm_labels_pred = (cm_scores >= self.fusion.comment_threshold).astype(int)

        comment_scores_by_acc: dict[str, list[float]] = defaultdict(list)
        comment_sim_by_acc: dict[str, list[float]] = defaultdict(list)
        comment_summary_by_acc: dict[str, dict[str, Any]] = {}
        for aid, sc, mx_sim, lp in zip(cm_authors, cm_scores, cm_sim_feats[:, 0], cm_labels_pred):
            comment_scores_by_acc[aid].append(float(sc))
            comment_sim_by_acc[aid].append(float(mx_sim))
            s = comment_summary_by_acc.setdefault(aid, {"max_sim": 0.0, "suspicious_count": 0, "total_count": 0})
            s["max_sim"] = max(s["max_sim"], float(mx_sim))
            s["suspicious_count"] += int(lp)
            s["total_count"] += 1

        text_sim_pairs = _build_text_sim_pairs(cm_authors, cm_sim_mat, threshold=0.80)
        follow_edges = [
            (r["source"], r["target"])
            for _, r in ds.edges[ds.edges["type"] == "follow"].iterrows()
        ]
        ts_sec = (cm_df["ts_dt"] - cm_df["ts_dt"].min()).dt.total_seconds().to_numpy()
        reply_edges = list(zip(cm_authors, cm_posts, ts_sec.tolist()))

        ref_date = ds.events["ts_dt"].max() if len(ds.events) else cm_df["ts_dt"].max()
        join_age_days = (ref_date - pd.to_datetime(acc_df["join_date"])).dt.days.clip(lower=1).to_numpy(dtype=float)
        account_stats = {
            aid: {
                "followers": float(row["followers"]),
                "following": float(row["following"]),
                "posts_count": float(row["posts_count"]),
                "join_age_days": float(join_age_days[idx]),
            }
            for idx, (aid, (_, row)) in enumerate(zip(account_ids, acc_df.iterrows()))
        }

        graph_out = compute_graph_and_temporal_features(
            account_ids=account_ids,
            follow_edges=follow_edges,
            reply_edges=reply_edges,
            account_stats=account_stats,
            avatar_embs=avatar_embs,
            comment_scores_by_acc=comment_scores_by_acc,
            comment_sim_by_acc=comment_sim_by_acc,
            text_sim_pairs=text_sim_pairs,
        )

        gnn_probs, gnn_embs = self._infer_gnn(graph_out["node_features"], graph_out["adj_gnn"])
        imp_matches, imp_max_score = detect_impersonators(
            account_ids, handles, display_names, followers, avatar_embs
        )
        X_fusion = self.fusion.build_fusion_matrix(graph_out, gnn_probs, handles, imp_max_score)
        coord_scores = self.fusion.predict_proba(X_fusion)
        is_bot_pred = (coord_scores >= self.fusion.bot_threshold).astype(int)

        pred_cluster_map, cluster_summaries = discover_coordinated_clusters(
            account_ids, coord_scores, is_bot_pred, graph_out, gnn_embs
        )
        bridges = detect_bridges(account_ids, handles, graph_out, coord_scores, is_bot_pred)

        imp_map = {m["impersonator"]: m for m in imp_matches}
        bridge_map = {b["account_id"]: b for b in bridges}

        provenance_cards = build_provenance_cards(
            account_ids, handles, coord_scores, is_bot_pred, pred_cluster_map,
            graph_out, comment_summary_by_acc, imp_map, bridge_map
        )

        account_predictions = []
        for i, aid in enumerate(account_ids):
            role = "organic"
            if aid in imp_map:
                role = "impersonator"
            elif aid in bridge_map and is_bot_pred[i] == 1:
                role = "bot_handler_bridge"
            elif aid in bridge_map:
                role = "benign_bridge"
            elif is_bot_pred[i] == 1:
                role = "coordinated_bot"

            account_predictions.append({
                "account_id": aid,
                "handle": handles[i],
                "display_name": display_names[i],
                "split": ds.account_splits.get(aid, "train"),
                "coordination_score": round(float(coord_scores[i]), 4),
                "gnn_score": round(float(gnn_probs[i]), 4),
                "nlp_score": round(float(np.mean(comment_scores_by_acc.get(aid, [0.0]))), 4),
                "avatar_max_sim": round(float(graph_out["av_max_sim"][i]), 4),
                "predicted_is_bot": int(is_bot_pred[i]),
                "predicted_cluster_id": int(pred_cluster_map.get(aid, -1)),
                "predicted_role": role,
                "true_is_bot": int(acc_df.iloc[i]["is_bot"]),
                "true_cluster_id": int(acc_df.iloc[i]["cluster_id"]),
                "true_is_impersonator": int(acc_df.iloc[i]["is_impersonator"]),
                "true_is_bridge": int(acc_df.iloc[i]["is_bridge"]),
            })

        comment_predictions = []
        for i, row in cm_df.iterrows():
            comment_predictions.append({
                "comment_id": row["comment_id"],
                "post_id": row["post_id"],
                "author_id": row["author_id"],
                "handle": cm_handles[i],
                "text": row["text"],
                "split": ds.post_splits.get(row["post_id"], "train"),
                "suspicious_score": round(float(cm_scores[i]), 4),
                "predicted_suspicious": int(cm_labels_pred[i]),
                "max_similarity": round(float(cm_sim_feats[i, 0]), 4),
                "true_suspicious": int(row["is_suspicious"]),
                "difficulty_level": int(row["difficulty_level"]),
                "true_cluster_id": int(row["cluster_id"]),
            })

        return {
            "dataset": ds,
            "graph_out": graph_out,
            "account_predictions": account_predictions,
            "comment_predictions": comment_predictions,
            "clusters": cluster_summaries,
            "impersonators": imp_matches,
            "bridges": bridges,
            "provenance_cards": provenance_cards,
            "predicted_coordinated_count": int(is_bot_pred.sum()),
        }

    # ------------------------------------------------------------------
    # Headline USP: Live Screenshot-to-Graph Reconstruction & Detection
    # ------------------------------------------------------------------
    def analyze_screenshots(
        self,
        image_inputs: list[str | Path | Image.Image],
        filenames: list[str] | None = None,
        progress_cb: Any | None = None,
    ) -> dict[str, Any]:
        """Reconstruct a hidden social graph & detect bots/impersonators from screenshots alone."""
        def _emit(step: str, pct: int, msg: str) -> None:
            if progress_cb is not None:
                progress_cb({"step": step, "progress": pct, "message": msg})

        _emit("ocr", 15, f"Running RapidOCR & layout extraction on {len(image_inputs)} screenshot(s)...")
        parsed_list: list[ParsedScreenshot] = []
        for idx_im, img_in in enumerate(image_inputs):
            parsed_list.append(parse_screenshot(img_in, avatar_encoder=self.avatar_encoder))
            _emit("ocr", 15 + int(25 * (idx_im + 1) / max(1, len(image_inputs))), f"Parsed screenshot {idx_im + 1}/{len(image_inputs)}")

        # Collect unique accounts and comment events across all uploaded screenshots
        acc_handles: dict[str, str] = {}
        acc_avatars: dict[str, np.ndarray] = {}
        acc_stats: dict[str, dict[str, float]] = {}
        acc_display_names: dict[str, str] = {}
        extracted_comments: list[dict[str, Any]] = []
        reply_edges: list[tuple[str, str, float]] = []
        follow_edges: list[tuple[str, str]] = []

        for s_idx, p in enumerate(parsed_list):
            fname = filenames[s_idx] if filenames and s_idx < len(filenames) else f"screenshot_{s_idx+1}"
            if p.layout_type == "profile":
                h = p.profile_handle or f"@profile_{s_idx+1}"
                aid = h.lstrip("@").lower()
                acc_handles[aid] = h
                acc_display_names[aid] = p.profile_display_name or aid
                if p.profile_avatar_crop is not None:
                    acc_avatars[aid] = p.profile_avatar_crop
                acc_stats[aid] = {
                    "followers": float(p.counts.get("followers", 100)),
                    "following": float(p.counts.get("following", 100)),
                    "posts_count": float(p.counts.get("posts", 10)),
                    "join_age_days": 90.0,
                }
            else:
                # Register post author/target node
                au_h = p.post_author_handle or f"@author_{s_idx+1}"
                au_id = au_h.lstrip("@").lower()
                acc_handles.setdefault(au_id, au_h)
                acc_display_names.setdefault(au_id, au_id)
                acc_stats.setdefault(au_id, {"followers": 2500.0, "following": 200.0, "posts_count": 40.0, "join_age_days": 400.0})

                for c_idx, c in enumerate(p.comments):
                    aid = c.handle.lstrip("@").lower()
                    acc_handles[aid] = c.handle
                    acc_display_names.setdefault(aid, aid)
                    if c.avatar_crop is not None and aid not in acc_avatars:
                        acc_avatars[aid] = c.avatar_crop
                    acc_stats.setdefault(aid, {"followers": 80.0, "following": 650.0, "posts_count": 5.0, "join_age_days": 15.0})

                    post_node_id = f"{fname}::{c.target_post_hint}"
                    # Negative relative seconds so recent bursts (e.g. 31s, 1m, 2m) cluster tightly in time
                    ts_val = float(100_000 - c.rel_seconds)
                    reply_edges.append((aid, post_node_id, ts_val))
                    follow_edges.append((aid, au_id))
                    extracted_comments.append({
                        "screenshot_index": s_idx,
                        "screenshot_name": fname,
                        "handle": c.handle,
                        "account_id": aid,
                        "text": c.text,
                        "rel_time": c.rel_time or "0m",
                        "rel_seconds": c.rel_seconds,
                        "target_post": post_node_id,
                        "is_post_author_reply": bool(getattr(c, "is_post_author_reply", False)),
                        "ocr_confidence": c.confidence,
                        "bbox": c.bbox,
                    })

        account_ids = sorted(acc_handles.keys())
        handles = [acc_handles[a] for a in account_ids]
        display_names = [acc_display_names.get(a, a) for a in account_ids]

        # Encode extracted avatars (and check against reference dataset avatars if any!)
        av_embs = np.zeros((len(account_ids), 128), dtype=np.float32)
        has_av = []
        valid_imgs = []
        valid_idx = []
        for i, aid in enumerate(account_ids):
            if aid in acc_avatars:
                valid_imgs.append(acc_avatars[aid])
                valid_idx.append(i)
                has_av.append(True)
            else:
                has_av.append(False)

        _emit("vision", 48, "Encoding extracted avatars with contrastive AvatarEmbedNet CNN...")
        if valid_imgs:
            encs = self.avatar_encoder.encode_batch(valid_imgs)
            av_embs = np.zeros((len(account_ids), encs.shape[1]), dtype=np.float32)
            for idx_pos, emb in zip(valid_idx, encs):
                av_embs[idx_pos] = emb

        # Cross-check against reference platform dataset (handles & avatars)
        ref_matches: list[dict[str, Any]] = []
        if len(self.ref_handles) > 0:
            for i, aid in enumerate(account_ids):
                # Handle match against reference accounts (impersonation or known account)
                best_h_sim, best_h_j = 0.0, -1
                for j, rh in enumerate(self.ref_handles):
                    sim = handle_similarity(handles[i], rh)
                    if sim > best_h_sim:
                        best_h_sim = sim
                        best_h_j = j
                best_av_sim, best_av_j = 0.0, -1
                if has_av[i] and self.ref_avatar_embs is not None and av_embs.shape[1] == self.ref_avatar_embs.shape[1]:
                    sims = self.ref_avatar_embs @ av_embs[i]
                    best_av_j = int(np.argmax(sims))
                    best_av_sim = float(sims[best_av_j])
                if best_h_sim >= 0.80 or best_av_sim >= 0.88:
                    ref_idx = best_av_j if best_av_sim >= 0.88 else best_h_j
                    ref_matches.append({
                        "extracted_handle": handles[i],
                        "matched_platform_account": self.ref_account_ids[ref_idx],
                        "matched_platform_handle": "@" + self.ref_handles[ref_idx],
                        "handle_similarity": round(best_h_sim, 3),
                        "avatar_similarity": round(best_av_sim, 3),
                    })

        _emit("nlp", 64, "Scoring comments with Sentence-BERT + stylometry...")
        # Score extracted comments with trained NLP engine + corpus comparison
        if extracted_comments:
            c_texts = [c["text"] for c in extracted_comments]
            c_authors = [c["account_id"] for c in extracted_comments]
            c_posts = [c["target_post"] for c in extracted_comments]
            c_handles = [c["handle"] for c in extracted_comments]
            c_pred = self.nlp.predict_comments(c_texts, c_handles, c_authors, c_posts)
            c_scores = c_pred["scores"]
            c_sim_feats = c_pred["sim_feats"]
            c_sim_mat = c_pred["sim_mat"]

            # Boost for cross-screenshot / known-bot-template match against reference dataset
            if self.ref_comment_embs is not None and len(c_pred["embs"]) > 0 and c_pred["embs"].shape[1] == self.ref_comment_embs.shape[1]:
                ref_sims = c_pred["embs"] @ self.ref_comment_embs.T
                bot_mask = (self.ref_comment_labels == 1)
                if bot_mask.any():
                    max_bot_ref_sim = ref_sims[:, bot_mask].max(axis=1)
                    c_scores = np.maximum(c_scores, np.where(max_bot_ref_sim >= 0.78, max_bot_ref_sim * 0.96, 0.0))

            # Boost short/emoji/merged-word burst repetition common on Instagram spam farms
            # Exclude post-author replies & week-old organic emoji reactions from burst flagging
            from rapidfuzz import fuzz as _fuzz
            norm_nospace = [re.sub(r"[^a-z0-9]+", "", t.lower()) for t in c_texts]
            is_emoji_placeholder = [t.startswith("[") and t.endswith("]") for t in c_texts]
            for i in range(len(extracted_comments)):
                if extracted_comments[i].get("is_post_author_reply"):
                    c_scores[i] = min(float(c_scores[i]), 0.12)
                    continue
                dup_in_batch = 0
                best_nospace_sim = 0.0
                for j in range(len(norm_nospace)):
                    if i == j or c_authors[i] == c_authors[j]:
                        continue
                    if extracted_comments[j].get("is_post_author_reply"):
                        continue
                    # Emoji-only reactions are only suspicious in fine-grained sub-hour bursts (not 6w/7w quantized timestamps)
                    dt = abs(extracted_comments[i]["rel_seconds"] - extracted_comments[j]["rel_seconds"])
                    is_coarse_time = extracted_comments[i]["rel_seconds"] >= 3600 or extracted_comments[j]["rel_seconds"] >= 3600
                    if (is_emoji_placeholder[i] or is_emoji_placeholder[j]) and (dt > 900 or is_coarse_time):
                        continue
                    if norm_nospace[i] and norm_nospace[j]:
                        ns_sim = _fuzz.ratio(norm_nospace[i], norm_nospace[j]) / 100.0
                        if ns_sim > best_nospace_sim:
                            best_nospace_sim = ns_sim
                        if ns_sim >= 0.88 and dt <= 900 and not is_coarse_time:
                            dup_in_batch += 1
                c_sim_feats[i, 0] = max(float(c_sim_feats[i, 0]), best_nospace_sim)
                if dup_in_batch >= 1 or (
                    c_sim_feats[i, 0] >= 0.78
                    and not is_emoji_placeholder[i]
                    and extracted_comments[i]["rel_seconds"] < 3600
                ):
                    c_scores[i] = max(float(c_scores[i]), min(0.96, 0.72 + 0.10 * dup_in_batch))
                # Repeated commenter posting distinct or burst comments in same screenshot within <= 2m
                same_author_burst = sum(
                    1 for j in range(len(extracted_comments))
                    if i != j
                    and c_authors[i] == c_authors[j]
                    and extracted_comments[i]["rel_seconds"] < 3600
                    and abs(extracted_comments[i]["rel_seconds"] - extracted_comments[j]["rel_seconds"]) <= 120
                    and (
                        extracted_comments[i]["screenshot_index"] == extracted_comments[j]["screenshot_index"]
                        or c_texts[i] != c_texts[j]
                    )
                )
                if same_author_burst >= 1:
                    c_scores[i] = max(float(c_scores[i]), 0.78)
        else:
            c_scores = np.zeros(0, dtype=np.float32)
            c_sim_feats = np.zeros((0, 6), dtype=np.float32)
            c_sim_mat = np.zeros((0, 0), dtype=np.float32)

        comment_scores_by_acc: dict[str, list[float]] = defaultdict(list)
        comment_sim_by_acc: dict[str, list[float]] = defaultdict(list)
        comment_summary_by_acc: dict[str, dict[str, Any]] = {}

        for idx_c, c in enumerate(extracted_comments):
            sc = float(c_scores[idx_c])
            mx = float(c_sim_feats[idx_c, 0])
            c["suspicious_score"] = round(sc, 4)
            c["is_suspicious"] = int(sc >= min(self.fusion.comment_threshold, 0.55))
            c["max_similarity"] = round(mx, 4)
            aid = c["account_id"]
            comment_scores_by_acc[aid].append(sc)
            comment_sim_by_acc[aid].append(mx)
            sm = comment_summary_by_acc.setdefault(aid, {"max_sim": 0.0, "suspicious_count": 0, "total_count": 0})
            sm["max_sim"] = max(sm["max_sim"], mx)
            sm["suspicious_count"] += c["is_suspicious"]
            sm["total_count"] += 1

        text_sim_pairs = _build_text_sim_pairs(
            [c["account_id"] for c in extracted_comments], c_sim_mat, threshold=0.78
        )

        _emit("graph", 82, "Reconstructing multiplex graph & running GraphSAGE GNN + Louvain...")
        graph_out = compute_graph_and_temporal_features(
            account_ids=account_ids,
            follow_edges=follow_edges,
            reply_edges=reply_edges,
            account_stats=acc_stats,
            avatar_embs=av_embs if len(valid_imgs) > 1 else None,
            comment_scores_by_acc=comment_scores_by_acc,
            comment_sim_by_acc=comment_sim_by_acc,
            text_sim_pairs=text_sim_pairs,
        )
        gnn_probs, gnn_embs = self._infer_gnn(graph_out["node_features"], graph_out["adj_gnn"])

        followers_arr = np.array([acc_stats[a]["followers"] for a in account_ids], dtype=np.float32)
        imp_matches, imp_max_score = detect_impersonators(
            account_ids, handles, display_names, followers_arr, av_embs if len(valid_imgs) > 1 else None
        )

        X_fusion = self.fusion.build_fusion_matrix(graph_out, gnn_probs, handles, imp_max_score)
        coord_scores = self.fusion.predict_proba(X_fusion)
        # In screenshot-only mode where follow graph is partial, weight observed comment + burst + avatar corroboration
        for i, aid in enumerate(account_ids):
            c_sc = float(np.mean(comment_scores_by_acc.get(aid, [0.0])))
            burst_sig = min(1.0, graph_out["co_burst_hits"][i] / 3.0)
            av_sig = float(graph_out["av_max_sim"][i]) if graph_out["av_max_sim"][i] >= 0.88 else 0.0
            if c_sc > 0:
                corrob = 0.55 * c_sc + 0.25 * burst_sig + 0.20 * max(av_sig, float(gnn_probs[i]))
                coord_scores[i] = float(max(coord_scores[i], corrob))
            # Post authors without suspicious comments shouldn't be marked bots just from incoming edges
            if aid not in comment_scores_by_acc and len(extracted_comments) > 0:
                coord_scores[i] = min(coord_scores[i], 0.25)

        is_bot_pred = (coord_scores >= 0.52).astype(int)
        pred_cluster_map, cluster_summaries = discover_coordinated_clusters(
            account_ids, coord_scores, is_bot_pred, graph_out, gnn_embs
        )
        bridges = detect_bridges(account_ids, handles, graph_out, coord_scores, is_bot_pred)

        imp_map = {m["impersonator"]: m for m in imp_matches}
        bridge_map = {b["account_id"]: b for b in bridges}
        provenance_cards = build_provenance_cards(
            account_ids, handles, coord_scores, is_bot_pred, pred_cluster_map,
            graph_out, comment_summary_by_acc, imp_map, bridge_map
        )

        # Build graph JSON (accounts + post nodes + typed edges) for interactive UI
        nodes = []
        for i, aid in enumerate(account_ids):
            nodes.append({
                "id": aid,
                "label": handles[i],
                "kind": "account",
                "coordination_score": round(float(coord_scores[i]), 4),
                "is_flagged": int(is_bot_pred[i]),
                "cluster_id": int(pred_cluster_map.get(aid, -1)),
                "comment_count": int(comment_summary_by_acc.get(aid, {}).get("total_count", 0)),
            })
        post_nodes = sorted({c["target_post"] for c in extracted_comments})
        for pn in post_nodes:
            nodes.append({
                "id": pn,
                "label": pn.split("::")[-1],
                "kind": "post",
                "coordination_score": 0.0,
                "is_flagged": 0,
                "cluster_id": -1,
            })

        edges_json = []
        seen_e = set()
        for aid, pn, _ in reply_edges:
            key = ("comment", aid, pn)
            if key not in seen_e:
                seen_e.add(key)
                edges_json.append({"source": aid, "target": pn, "type": "comment", "weight": 1.0})
        for u, v, sim in text_sim_pairs:
            edges_json.append({"source": u, "target": v, "type": "text_similarity", "weight": round(sim, 3)})
        adj_coord = graph_out["adj_coord"]
        for i in range(len(account_ids)):
            for j in range(i + 1, len(account_ids)):
                if graph_out["av_max_sim"][i] >= 0.88 and abs(float(av_embs[i] @ av_embs[j])) >= 0.88:
                    edges_json.append({"source": account_ids[i], "target": account_ids[j], "type": "avatar_reuse", "weight": 1.0})
                elif adj_coord[i, j] >= 2.0:
                    edges_json.append({"source": account_ids[i], "target": account_ids[j], "type": "co_burst", "weight": round(float(adj_coord[i, j]), 2)})

        return {
            "screenshots": [
                {
                    "filename": filenames[idx] if filenames and idx < len(filenames) else f"screenshot_{idx+1}",
                    "layout_type": p.layout_type,
                    "image_size": list(p.image_size),
                    "post_author": p.post_author_handle,
                    "post_text": p.post_text,
                    "counts": p.counts,
                    "profile": {
                        "display_name": p.profile_display_name,
                        "handle": p.profile_handle,
                        "bio": p.profile_bio,
                    } if p.layout_type == "profile" else None,
                    "ocr_lines_count": len(p.raw_ocr_lines),
                }
                for idx, p in enumerate(parsed_list)
            ],
            "extracted_comments": extracted_comments,
            "clusters": cluster_summaries,
            "impersonators": imp_matches,
            "bridges": bridges,
            "reference_platform_matches": ref_matches,
            "provenance_cards": provenance_cards,
            "graph": {"nodes": nodes, "edges": edges_json},
            "summary": {
                "accounts_extracted": len(account_ids),
                "comments_extracted": len(extracted_comments),
                "suspicious_comments": int(sum(c["is_suspicious"] for c in extracted_comments)),
                "flagged_accounts": int(is_bot_pred.sum()),
                "clusters_found": len(cluster_summaries),
            },
        }
