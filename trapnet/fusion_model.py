"""Cross-Modal Fusion, Cluster Scoring, Impersonation & Bridge Intelligence, and Provenance Cards."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from rapidfuzz import fuzz
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from trapnet.nlp_engine import handle_features, handle_similarity


class MultimodalFusionDetector:
    """Fuses Vision, NLP, and GNN/Graph signals into scores, clusters, roles, and provenance."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.lr = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
        self.hgb = HistGradientBoostingClassifier(
            max_iter=200, max_depth=3, learning_rate=0.05, random_state=42,
            early_stopping=True, n_iter_no_change=12, validation_fraction=0.15,
            l2_regularization=0.15,
        )
        self.bot_threshold: float = 0.50
        self.comment_threshold: float = 0.50
        self.fitted: bool = False

    def build_fusion_matrix(
        self,
        graph_out: dict[str, Any],
        gnn_probs: np.ndarray,
        handles: list[str],
        imp_max_score: np.ndarray,
    ) -> np.ndarray:
        """Combine node/graph/temporal features + GNN probability + NLP + Vision + Handle features."""
        nf = graph_out["node_features"]  # (N, 21)
        hf = np.stack([handle_features(h) for h in handles])  # (N, 7)
        X = np.column_stack([
            nf,
            gnn_probs.astype(np.float32),
            imp_max_score.astype(np.float32),
            hf,
        ]).astype(np.float32)
        return X

    def fit(
        self,
        X: np.ndarray,
        y_bot: np.ndarray,
        train_mask: np.ndarray,
        val_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Train fusion classifier on train_mask and tune bot threshold on val_mask."""
        X_tr = X[train_mask]
        y_tr = y_bot[train_mask]
        X_tr_s = self.scaler.fit_transform(X_tr)
        self.lr.fit(X_tr_s, y_tr)
        self.hgb.fit(X_tr, y_tr)
        self.fitted = True

        # Tune threshold on val_mask for optimal F1
        if val_mask is not None and val_mask.any() and y_bot[val_mask].sum() > 0:
            probs_val = self.predict_proba(X[val_mask])
            y_val = y_bot[val_mask]
            best_t, best_f1 = 0.50, -1.0
            for t in np.linspace(0.25, 0.80, 23):
                pred = (probs_val >= t).astype(int)
                tp = int(((pred == 1) & (y_val == 1)).sum())
                fp = int(((pred == 1) & (y_val == 0)).sum())
                fn = int(((pred == 0) & (y_val == 1)).sum())
                f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
                if f1 > best_f1:
                    best_f1 = f1
                    best_t = float(t)
            self.bot_threshold = best_t

        return {"bot_threshold": round(self.bot_threshold, 3), "train_accounts": int(train_mask.sum())}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            # Zero-shot fusion fallback: GNN + comment_score + avatar_reuse + burst
            gnn_p = X[:, 21]
            c_score = X[:, 17]
            av_reuse = X[:, 15]
            burst = X[:, 14]
            return np.clip(0.35 * gnn_p + 0.30 * c_score + 0.20 * av_reuse + 0.15 * burst, 0.0, 1.0)
        Xs = self.scaler.transform(X)
        p1 = self.lr.predict_proba(Xs)[:, 1]
        p2 = self.hgb.predict_proba(X)[:, 1]
        return (0.45 * p1 + 0.55 * p2).astype(np.float32)


def detect_impersonators(
    account_ids: list[str],
    handles: list[str],
    display_names: list[str],
    followers: np.ndarray,
    avatar_embs: np.ndarray | None,
    is_bot_probs: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Cross-modal impersonation detector: visual avatar similarity + handle/name similarity."""
    n = len(account_ids)
    max_imp_score = np.zeros(n, dtype=np.float32)
    matches: list[dict[str, Any]] = []
    if n <= 1:
        return matches, max_imp_score

    av_sim_mat = (avatar_embs @ avatar_embs.T) if (avatar_embs is not None and len(avatar_embs) == n) else np.zeros((n, n))

    for i in range(n):
        best_score = 0.0
        best_j = -1
        best_detail: dict[str, float] = {}
        for j in range(n):
            if i == j:
                continue
            # Candidate target should have meaningfully more followers (or established account)
            if followers[j] <= max(followers[i] * 1.5, 400):
                continue
            h_sim = handle_similarity(handles[i], handles[j])
            dn_sim = (
                fuzz.ratio(display_names[i].lower().strip(), display_names[j].lower().strip()) / 100.0
                if display_names[i] and display_names[j]
                else 0.0
            )
            av_sim = float(av_sim_mat[i, j]) if avatar_embs is not None else 0.0

            # Cross-modal corroboration: require handle or display name match AND avatar match
            if av_sim >= 0.70 and (h_sim >= 0.72 or dn_sim >= 0.85):
                score = 0.45 * h_sim + 0.25 * dn_sim + 0.30 * av_sim
                if score > best_score:
                    best_score = score
                    best_j = j
                    best_detail = {"handle_sim": h_sim, "display_name_sim": dn_sim, "avatar_sim": av_sim}

        max_imp_score[i] = float(best_score)
        # Skip accounts that are already core spam bots unless strong target link
        if best_j != -1 and best_score >= 0.78:
            matches.append({
                "impersonator": account_ids[i],
                "impersonator_handle": handles[i],
                "target": account_ids[best_j],
                "target_handle": handles[best_j],
                "confidence": round(float(best_score), 4),
                "handle_similarity": round(best_detail["handle_sim"], 4),
                "display_name_similarity": round(best_detail["display_name_sim"], 4),
                "avatar_similarity": round(best_detail["avatar_sim"], 4),
            })

    matches.sort(key=lambda x: -x["confidence"])
    return matches, max_imp_score


def detect_bridges(
    account_ids: list[str],
    handles: list[str],
    graph_out: dict[str, Any],
    coord_scores: np.ndarray,
    is_bot_pred: np.ndarray,
) -> list[dict[str, Any]]:
    """Detect bot-handler bridges and benign cross-community bridges via graph participation."""
    n = len(account_ids)
    follow_graph = graph_out["follow_graph"]
    follow_part = graph_out["follow_partition"]
    participation = graph_out["participation"]
    second_comm_recip = graph_out["second_comm_recip"]
    betw = graph_out["betweenness"]

    bridges: list[dict[str, Any]] = []
    for i, aid in enumerate(account_ids):
        p = float(participation[i])
        sec_rec = float(second_comm_recip[i])
        b_cent = float(betw.get(aid, 0.0))

        # Summarize communities connected via reciprocal/outgoing ties
        nbr_comms = defaultdict(int)
        nbr_bot_comms = defaultdict(int)
        for nb in set(follow_graph.successors(aid)) | set(follow_graph.predecessors(aid)):
            nbr_comms[follow_part[nb]] += 1
        # Check reciprocal cross-community links OR high-participation bot-cluster span
        is_bot_bridge_hub = (
            is_bot_pred[i] == 1
            and p >= 0.65
            and float(graph_out["reciprocal_deg"][i]) >= 8.0
            and b_cent >= 0.008
            and sec_rec >= 1.0
        )
        is_bridge = (p >= 0.44 and sec_rec >= 3.0) or (p >= 0.46 and b_cent >= 0.015 and sec_rec >= 2.0) or is_bot_bridge_hub
        if is_bridge:
            top_comms = sorted(nbr_comms.items(), key=lambda x: -x[1])[:3]
            b_type = "bot_handler" if (is_bot_pred[i] == 1 or coord_scores[i] >= 0.45) else "benign_community_bridge"
            bridges.append({
                "account_id": aid,
                "handle": handles[i],
                "bridge_type": b_type,
                "participation_coeff": round(p, 4),
                "second_community_reciprocal_links": int(sec_rec),
                "betweenness": round(b_cent, 5),
                "coordination_score": round(float(coord_scores[i]), 4),
                "connected_communities": [f"group_{c} ({cnt} links)" for c, cnt in top_comms],
            })

    bridges.sort(key=lambda x: -(x["second_community_reciprocal_links"] + 5 * x["participation_coeff"]))
    return bridges


def discover_coordinated_clusters(
    account_ids: list[str],
    coord_scores: np.ndarray,
    is_bot_pred: np.ndarray,
    graph_out: dict[str, Any],
    gnn_embs: np.ndarray | None = None,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Partition flagged coordinated accounts into distinct bot clusters with confidence."""
    idx_of = {a: i for i, a in enumerate(account_ids)}
    coord_part = graph_out["coord_partition"]
    adj_coord = graph_out["adj_coord"]

    flagged_ids = [aid for i, aid in enumerate(account_ids) if is_bot_pred[i] == 1]
    groups: dict[int, list[str]] = defaultdict(list)
    for aid in flagged_ids:
        groups[coord_part[aid]].append(aid)

    # Merge tiny singleton/pair groups into strongest connected cluster or drop noise
    large_groups = {gid: mems for gid, mems in groups.items() if len(mems) >= 3}
    small_mems = [aid for gid, mems in groups.items() if len(mems) < 3 for aid in mems]

    for aid in small_mems:
        iu = idx_of[aid]
        best_gid, best_w = None, 0.0
        for gid, mems in large_groups.items():
            w = float(sum(adj_coord[iu, idx_of[m]] for m in mems))
            if w > best_w:
                best_w = w
                best_gid = gid
        if best_gid is not None and best_w > 0.4:
            large_groups[best_gid].append(aid)

    # Relabel clusters 0..K-1 sorted by mean coordination score
    account_to_pred_cluster: dict[str, int] = {aid: -1 for aid in account_ids}
    cluster_summaries: list[dict[str, Any]] = []

    ordered = sorted(
        large_groups.values(),
        key=lambda mems: -np.mean([coord_scores[idx_of[m]] for m in mems]),
    )
    for new_cid, mems in enumerate(ordered):
        idxs = [idx_of[m] for m in mems]
        for m in mems:
            account_to_pred_cluster[m] = new_cid
        sub_adj = adj_coord[np.ix_(idxs, idxs)]
        possible_edges = max(1, len(idxs) * (len(idxs) - 1))
        density = float((sub_adj > 0).sum() / possible_edges)
        mean_score = float(np.mean([coord_scores[ix] for ix in idxs]))
        av_shared = float(np.mean([graph_out["av_max_sim"][ix] >= 0.90 for ix in idxs]))
        burst_rate = float(np.mean([graph_out["co_burst_hits"][ix] > 0 for ix in idxs]))
        conf = float(np.clip(0.55 * mean_score + 0.25 * min(1.0, density * 1.5) + 0.20 * max(av_shared, burst_rate), 0.0, 0.999))

        cluster_summaries.append({
            "cluster_id": new_cid,
            "size": len(mems),
            "members": sorted(mems),
            "manipulation_confidence": round(conf, 4),
            "mean_coordination_score": round(mean_score, 4),
            "intra_cluster_density": round(density, 4),
            "avatar_reuse_fraction": round(av_shared, 4),
            "temporal_burst_fraction": round(burst_rate, 4),
        })

    return account_to_pred_cluster, cluster_summaries


def build_provenance_cards(
    account_ids: list[str],
    handles: list[str],
    coord_scores: np.ndarray,
    is_bot_pred: np.ndarray,
    pred_cluster_map: dict[str, int],
    graph_out: dict[str, Any],
    comment_summary_by_acc: dict[str, dict[str, Any]],
    impersonator_map: dict[str, dict[str, Any]],
    bridge_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build verifiable provenance cards explaining WHY each account/cluster was flagged."""
    cards: list[dict[str, Any]] = []
    idx_of = {a: i for i, a in enumerate(account_ids)}
    adj_coord = graph_out["adj_coord"]
    follow_graph = graph_out["follow_graph"]

    for i, aid in enumerate(account_ids):
        is_flagged = (is_bot_pred[i] == 1) or (aid in impersonator_map) or (aid in bridge_map)
        if not is_flagged:
            continue

        evidences: list[str] = []
        csum = comment_summary_by_acc.get(aid, {})
        max_sim = float(csum.get("max_sim", 0.0))
        susp_cnt = int(csum.get("suspicious_count", 0))
        total_cnt = int(csum.get("total_count", 0))
        if max_sim >= 0.65 or susp_cnt > 0:
            evidences.append(
                f"{int(round(max_sim * 100))}% peak comment similarity ({susp_cnt}/{total_cnt} suspicious comments)"
            )

        av_deg = int(graph_out["av_reuse_deg"][i])
        av_sim = float(graph_out["av_max_sim"][i])
        if av_deg >= 1 or av_sim >= 0.88:
            evidences.append(f"Visual avatar match ({av_sim:.2f} sim across {max(1, av_deg)} account(s))")

        # Reciprocal intra-cluster follows
        cid = pred_cluster_map.get(aid, -1)
        recip = int(graph_out["reciprocal_deg"][i])
        burst = int(graph_out["co_burst_hits"][i])
        if recip > 0 or burst > 0:
            evidences.append(f"{recip} reciprocal follows; {burst} tight co-commenting burst links")

        if aid in impersonator_map:
            im = impersonator_map[aid]
            evidences.append(
                f"Impersonates @{im['target_handle'].lstrip('@')} "
                f"(handle sim {im['handle_similarity']:.2f}, avatar sim {im['avatar_similarity']:.2f})"
            )

        if aid in bridge_map:
            br = bridge_map[aid]
            evidences.append(
                f"Bridge ({br['bridge_type']}): participation={br['participation_coeff']:.2f}, "
                f"{br['second_community_reciprocal_links']} cross-group reciprocal links"
            )

        # Peer accounts linked via coordination graph
        nbrs = [
            account_ids[j] for j in np.argsort(-adj_coord[i])[:5]
            if j != i and adj_coord[i, j] > 0.5
        ]

        role = "organic"
        if aid in impersonator_map:
            role = "impersonator"
        elif aid in bridge_map and is_bot_pred[i] == 1:
            role = "bot_handler_bridge"
        elif aid in bridge_map:
            role = "benign_bridge"
        elif is_bot_pred[i] == 1:
            role = "coordinated_bot"

        cards.append({
            "account_id": aid,
            "handle": handles[i],
            "role": role,
            "coordination_score": round(float(coord_scores[i]), 4),
            "predicted_cluster_id": cid,
            "evidence_items": evidences,
            "summary": "; ".join(evidences) if evidences else "Low-confidence structural anomaly",
            "linked_peers": nbrs,
            "follow_in_degree": int(follow_graph.in_degree(aid)),
            "follow_out_degree": int(follow_graph.out_degree(aid)),
        })

    cards.sort(key=lambda c: -c["coordination_score"])
    return cards
