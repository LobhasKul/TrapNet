"""Multiplex Graph Construction, Louvain Clustering, Bridge Intelligence, and PyTorch GraphSAGE GNN."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import community as community_louvain
import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphSAGELayer(nn.Module):
    """Inductive GraphSAGE layer with self-loop + mean/weighted neighbor aggregation."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        neigh = torch.sparse.mm(adj, x) if adj.is_sparse else (adj @ x)
        h = self.lin_self(x) + self.lin_neigh(neigh)
        h = self.norm(h)
        return F.relu(self.dropout(h))


class CoordinationGNN(nn.Module):
    """2-layer GraphSAGE network for coordinated account detection & node embeddings."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, emb_dim: int = 32) -> None:
        super().__init__()
        self.conv1 = GraphSAGELayer(in_dim, hidden_dim, dropout=0.25)
        self.conv2 = GraphSAGELayer(hidden_dim, emb_dim, dropout=0.20)
        self.head = nn.Sequential(
            nn.Linear(emb_dim + in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = self.conv1(x, adj)
        h2 = self.conv2(h1, adj)
        logits = self.head(torch.cat([h2, x], dim=-1)).squeeze(-1)
        return logits, F.normalize(h2, p=2, dim=-1)


def _normalize_adj_matrix(A: np.ndarray) -> torch.Tensor:
    """Row-normalize weighted adjacency matrix A into a torch float tensor."""
    row_sum = A.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    A_norm = (A / row_sum).astype(np.float32)
    return torch.from_numpy(A_norm)


def compute_graph_and_temporal_features(
    account_ids: list[str],
    follow_edges: list[tuple[str, str]],
    reply_edges: list[tuple[str, str, float]],  # (account_id, post_id, timestamp_sec)
    account_stats: dict[str, dict[str, float]],
    avatar_embs: np.ndarray | None = None,
    comment_scores_by_acc: dict[str, list[float]] | None = None,
    comment_sim_by_acc: dict[str, list[float]] | None = None,
    text_sim_pairs: list[tuple[str, str, float]] | None = None,
) -> dict[str, Any]:
    """Build multiplex coordination graph, compute topological + bridge + temporal features."""
    n = len(account_ids)
    idx_of = {aid: i for i, aid in enumerate(account_ids)}

    # 1) Directed follow graph + Undirected follow graph
    G_dir = nx.DiGraph()
    G_dir.add_nodes_from(account_ids)
    for s, d in follow_edges:
        if s in idx_of and d in idx_of and s != d:
            G_dir.add_edge(s, d)

    G_undir = G_dir.to_undirected()

    # Reciprocal edges
    reciprocal_deg = np.zeros(n, dtype=np.float32)
    for u, v in G_dir.edges():
        if G_dir.has_edge(v, u):
            reciprocal_deg[idx_of[u]] += 1.0

    # Louvain community detection on the social follow graph (multi-resolution for sub-cluster bridges)
    if G_undir.number_of_edges() > 0:
        follow_part = community_louvain.best_partition(G_undir, random_state=42)
        follow_part_fine = community_louvain.best_partition(G_undir, resolution=2.2, random_state=42)
    else:
        follow_part = {aid: i for i, aid in enumerate(account_ids)}
        follow_part_fine = dict(follow_part)

    # Betweenness & clustering (exact when n <= 120, sampled otherwise)
    betw = (
        nx.betweenness_centrality(G_undir, k=None if n <= 120 else 120)
        if n > 2
        else {a: 0.0 for a in account_ids}
    )
    clust = nx.clustering(G_undir) if n > 2 else {a: 0.0 for a in account_ids}

    # Participation coefficient & multi-community reciprocal links (bridge signal)
    def _calc_participation(part_map: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
        p_arr = np.zeros(n, dtype=np.float32)
        sec_arr = np.zeros(n, dtype=np.float32)
        for i, aid in enumerate(account_ids):
            nbrs = list(G_undir.neighbors(aid))
            k_i = len(nbrs)
            if k_i == 0:
                continue
            counts = defaultdict(int)
            recip_counts = defaultdict(int)
            for nb in nbrs:
                c_nb = part_map[nb]
                counts[c_nb] += 1
                if G_dir.has_edge(aid, nb) and G_dir.has_edge(nb, aid):
                    recip_counts[c_nb] += 1
            p_arr[i] = float(1.0 - sum((cnt / k_i) ** 2 for cnt in counts.values()))
            recip_vals = sorted(recip_counts.values(), reverse=True)
            sec_arr[i] = float(recip_vals[1]) if len(recip_vals) >= 2 else 0.0
        return p_arr, sec_arr

    p_coarse, sec_coarse = _calc_participation(follow_part)
    p_fine, sec_fine = _calc_participation(follow_part_fine)
    participation = np.maximum(p_coarse, p_fine)
    second_comm_recip = np.maximum(sec_coarse, sec_fine)

    # 2) Co-targeting & temporal burstiness from post replies/comments
    post_commenters: dict[str, list[tuple[str, float]]] = defaultdict(list)
    acc_timestamps: dict[str, list[float]] = defaultdict(list)
    for aid, pid, ts in reply_edges:
        if aid in idx_of:
            post_commenters[pid].append((aid, ts))
            acc_timestamps[aid].append(ts)

    co_target_weights = defaultdict(float)
    co_burst_hits = np.zeros(n, dtype=np.float32)
    co_target_partners = [set() for _ in range(n)]

    for pid, items in post_commenters.items():
        # Sort by time to inspect burst overlap
        items_sorted = sorted(items, key=lambda x: x[1])
        m = len(items_sorted)
        for a_i in range(m):
            u, tu = items_sorted[a_i]
            iu = idx_of[u]
            for b_i in range(a_i + 1, m):
                v, tv = items_sorted[b_i]
                if u == v:
                    continue
                iv = idx_of[v]
                dt = abs(tv - tu)
                # Tight burst (<= 15m) vs medium coordination window (<= 4h)
                if dt <= 900:
                    w = 2.0
                    co_burst_hits[iu] += 1.0
                    co_burst_hits[iv] += 1.0
                elif dt <= 4 * 3600:
                    w = 0.9
                else:
                    w = 0.25
                pair = (min(iu, iv), max(iu, iv))
                co_target_weights[pair] += w
                co_target_partners[iu].add(iv)
                co_target_partners[iv].add(iu)

    # 3) Multiplex adjacency matrix A for GNN & coordinated cluster discovery
    A_gnn = np.zeros((n, n), dtype=np.float32)
    A_coord = np.zeros((n, n), dtype=np.float32)

    for u, v in G_undir.edges():
        iu, iv = idx_of[u], idx_of[v]
        is_recip = 1.5 if (G_dir.has_edge(u, v) and G_dir.has_edge(v, u)) else 0.7
        A_gnn[iu, iv] += is_recip
        A_gnn[iv, iu] += is_recip
        if G_dir.has_edge(u, v) and G_dir.has_edge(v, u):
            A_coord[iu, iv] += 0.8
            A_coord[iv, iu] += 0.8

    for (iu, iv), w in co_target_weights.items():
        A_gnn[iu, iv] += w
        A_gnn[iv, iu] += w
        if w >= 1.5:
            A_coord[iu, iv] += w
            A_coord[iv, iu] += w

    # Visual avatar similarity edges
    av_max_sim = np.zeros(n, dtype=np.float32)
    av_reuse_deg = np.zeros(n, dtype=np.float32)
    if avatar_embs is not None and len(avatar_embs) == n and n > 1:
        av_sim = avatar_embs @ avatar_embs.T
        np.fill_diagonal(av_sim, 0.0)
        av_max_sim = av_sim.max(axis=1).astype(np.float32)
        av_reuse_deg = (av_sim >= 0.90).sum(axis=1).astype(np.float32)
        high_i, high_j = np.where(av_sim >= 0.90)
        for iu, iv in zip(high_i, high_j):
            if iu < iv:
                A_gnn[iu, iv] += 2.5
                A_gnn[iv, iu] += 2.5
                A_coord[iu, iv] += 2.5
                A_coord[iv, iu] += 2.5

    # Text-similarity edges between accounts
    if text_sim_pairs:
        for u, v, sim in text_sim_pairs:
            if u in idx_of and v in idx_of and u != v:
                iu, iv = idx_of[u], idx_of[v]
                w = float(sim) * 2.0
                A_gnn[iu, iv] += w
                A_gnn[iv, iu] += w
                A_coord[iu, iv] += w
                A_coord[iv, iu] += w

    # 4) Assemble node feature matrix X (pure observable features, NO labels)
    feats = np.zeros((n, 21), dtype=np.float32)
    for i, aid in enumerate(account_ids):
        st = account_stats.get(aid, {})
        followers = float(st.get("followers", 0.0))
        following = float(st.get("following", 0.0))
        posts_cnt = float(st.get("posts_count", 0.0))
        join_age_days = float(st.get("join_age_days", 365.0))

        in_d = float(G_dir.in_degree(aid))
        out_d = float(G_dir.out_degree(aid))
        rec_d = float(reciprocal_deg[i])
        rec_ratio = rec_d / max(1.0, out_d)
        ff_ratio = np.log1p(following) - np.log1p(followers)

        c_scores = comment_scores_by_acc.get(aid, []) if comment_scores_by_acc else []
        c_sims = comment_sim_by_acc.get(aid, []) if comment_sim_by_acc else []
        mean_c_score = float(np.mean(c_scores)) if c_scores else 0.0
        max_c_score = float(np.max(c_scores)) if c_scores else 0.0
        mean_c_sim = float(np.mean(c_sims)) if c_sims else 0.0
        n_comments = float(len(c_scores))

        # Temporal burstiness: median inter-comment time (hours)
        tss = sorted(acc_timestamps.get(aid, []))
        if len(tss) >= 2:
            diffs = np.diff(tss)
            med_dt_h = float(np.median(diffs)) / 3600.0
        else:
            med_dt_h = 48.0

        feats[i] = [
            np.log1p(followers) / 10.0,
            np.log1p(following) / 10.0,
            np.clip(ff_ratio / 5.0, -1.5, 1.5),
            np.log1p(posts_cnt) / 7.0,
            np.clip(join_age_days / 1500.0, 0.0, 2.0),
            in_d / 30.0,
            out_d / 30.0,
            rec_d / 20.0,
            rec_ratio,
            float(betw.get(aid, 0.0)) * 10.0,
            float(clust.get(aid, 0.0)),
            float(participation[i]),
            float(second_comm_recip[i]) / 10.0,
            min(len(co_target_partners[i]), 30) / 30.0,
            min(co_burst_hits[i], 30.0) / 30.0,
            float(av_max_sim[i]),
            min(av_reuse_deg[i], 15.0) / 15.0,
            mean_c_score,
            max_c_score,
            mean_c_sim,
            np.clip(1.0 / (1.0 + med_dt_h), 0.0, 1.0) if n_comments > 0 else 0.0,
        ]

    # Coordination Louvain partition on A_coord
    G_coord = nx.Graph()
    G_coord.add_nodes_from(account_ids)
    ci, cj = np.where(A_coord > 0.35)
    for iu, iv in zip(ci, cj):
        if iu < iv:
            G_coord.add_edge(account_ids[iu], account_ids[iv], weight=float(A_coord[iu, iv]))
    coord_part = (
        community_louvain.best_partition(G_coord, weight="weight", resolution=1.25, random_state=42)
        if G_coord.number_of_edges() > 0
        else {aid: i for i, aid in enumerate(account_ids)}
    )
    coord_part_fine = (
        community_louvain.best_partition(G_coord, weight="weight", resolution=2.2, random_state=42)
        if G_coord.number_of_edges() > 0
        else dict(coord_part)
    )
    # Include cross-cluster reciprocal links on coordination partitions for bot-handler bridge detection
    _, sec_coord = _calc_participation(coord_part)
    _, sec_coord_fine = _calc_participation(coord_part_fine)
    second_comm_recip = np.maximum(second_comm_recip, np.maximum(sec_coord, sec_coord_fine))

    return {
        "account_ids": account_ids,
        "node_features": feats,
        "adj_gnn": A_gnn,
        "adj_coord": A_coord,
        "follow_graph": G_dir,
        "coord_graph": G_coord,
        "follow_partition": follow_part,
        "coord_partition": coord_part,
        "betweenness": betw,
        "clustering": clust,
        "participation": participation,
        "second_comm_recip": second_comm_recip,
        "reciprocal_deg": reciprocal_deg,
        "co_burst_hits": co_burst_hits,
        "av_max_sim": av_max_sim,
        "av_reuse_deg": av_reuse_deg,
    }


def train_gnn(
    node_features: np.ndarray,
    adj_gnn: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray | None = None,
    epochs: int = 160,
    lr: float = 4e-3,
) -> tuple[CoordinationGNN, np.ndarray, np.ndarray, dict[str, float]]:
    """Train 2-layer GraphSAGE GNN strictly on train_mask and return probs + embeddings."""
    torch.manual_seed(42)
    x_mean = node_features[train_mask].mean(axis=0, keepdims=True)
    x_std = node_features[train_mask].std(axis=0, keepdims=True) + 1e-5
    X_norm = ((node_features - x_mean) / x_std).astype(np.float32)

    X_t = torch.from_numpy(X_norm)
    adj_t = _normalize_adj_matrix(adj_gnn)
    y_t = torch.from_numpy(labels.astype(np.float32))
    tr_t = torch.from_numpy(train_mask)

    pos = float((labels[train_mask] == 1).sum())
    neg = float((labels[train_mask] == 0).sum())
    pos_weight = torch.tensor([max(1.0, neg / max(1.0, pos))], dtype=torch.float32)

    model = CoordinationGNN(in_dim=node_features.shape[1], hidden_dim=64, emb_dim=32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_state = None
    best_val_loss = float("inf")
    patience_count = 0
    for _ in range(epochs):
        model.train()
        logits, _ = model(X_t, adj_t)
        loss = crit(logits[tr_t], y_t[tr_t])
        opt.zero_grad()
        loss.backward()
        opt.step()

        if val_mask is not None and val_mask.any():
            model.eval()
            with torch.no_grad():
                v_logits, _ = model(X_t, adj_t)
                v_loss = float(crit(v_logits[torch.from_numpy(val_mask)], y_t[torch.from_numpy(val_mask)]).item())
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                    patience_count = 0
                else:
                    patience_count += 1
            if patience_count >= 20:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits, embs = model(X_t, adj_t)
        probs = torch.sigmoid(logits).numpy()
        embs_np = embs.numpy()

    return model, probs, embs_np, {"best_val_loss": round(best_val_loss if best_val_loss < 1e8 else 0.0, 4)}
