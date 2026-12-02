"""Dataset loader for TrapNet synthetic world and annotations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class TrapNetDataset:
    root: Path
    accounts: pd.DataFrame
    comments: pd.DataFrame
    posts: pd.DataFrame
    edges: pd.DataFrame
    events: pd.DataFrame
    annotations: list[dict[str, Any]]
    ground_truth: dict[str, Any]
    account_splits: dict[str, str]
    post_splits: dict[str, str]


def load_dataset(dataset_dir: str | Path = "TrapNet_Dataset") -> TrapNetDataset:
    """Load all TrapNet tables, annotations, and ground truth from dataset_dir."""
    root = Path(dataset_dir)
    accounts = pd.read_csv(root / "accounts.csv", keep_default_na=False)
    comments = pd.read_csv(root / "comments.csv", keep_default_na=False)
    posts = pd.read_csv(root / "posts.csv", keep_default_na=False)
    edges = pd.read_csv(root / "edges.csv", keep_default_na=False)
    events = pd.read_csv(root / "events.csv", keep_default_na=False)

    with open(root / "annotations.json", "r", encoding="utf-8") as f:
        annotations = json.load(f)
    with open(root / "ground_truth.json", "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    # Ensure numeric types
    for col in ("followers", "following", "posts_count", "avatar_group", "avatar_edited",
                "is_bot", "cluster_id", "community_id", "is_impersonator", "is_bridge"):
        accounts[col] = pd.to_numeric(accounts[col], errors="coerce").fillna(0).astype(int)

    for col in ("is_suspicious", "cluster_id", "difficulty_level"):
        comments[col] = pd.to_numeric(comments[col], errors="coerce").fillna(0).astype(int)
    comments["ts_dt"] = pd.to_datetime(comments["timestamp"])

    for col in ("likes", "shares", "comments"):
        posts[col] = pd.to_numeric(posts[col], errors="coerce").fillna(0).astype(int)
    posts["ts_dt"] = pd.to_datetime(posts["timestamp"])

    edges["is_planted_coordination"] = pd.to_numeric(
        edges["is_planted_coordination"], errors="coerce"
    ).fillna(0).astype(int)
    edges["ts_dt"] = pd.to_datetime(edges["timestamp"])

    events["is_planted"] = pd.to_numeric(events["is_planted"], errors="coerce").fillna(0).astype(int)
    events["ts_dt"] = pd.to_datetime(events["timestamp"])

    account_splits: dict[str, str] = {}
    post_splits: dict[str, str] = {}
    for item in annotations:
        if item.get("type") == "profile" and "account_id" in item:
            account_splits[item["account_id"]] = item.get("split", "train")
        elif item.get("type") == "post_comments" and "post_id" in item:
            post_splits[item["post_id"]] = item.get("split", "train")

    # Deterministic fallback split if any account/post was omitted
    def _hash_split(key: str) -> str:
        h = sum((i + 1) * ord(c) for i, c in enumerate(key)) % 10
        return "train" if h < 7 else ("val" if h < 8 else "test")

    for aid in accounts["account_id"]:
        account_splits.setdefault(aid, _hash_split(aid))
    for pid in posts["post_id"]:
        post_splits.setdefault(pid, _hash_split(pid))

    return TrapNetDataset(
        root=root,
        accounts=accounts,
        comments=comments,
        posts=posts,
        edges=edges,
        events=events,
        annotations=annotations,
        ground_truth=ground_truth,
        account_splits=account_splits,
        post_splits=post_splits,
    )
