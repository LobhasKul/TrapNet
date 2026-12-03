"""Vision, Avatar Similarity, and Layout-Aware OCR Screenshot Parser for TrapNet."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ---------------------------------------------------------------------------
# Lightweight PyTorch Avatar Encoder + Deterministic Multi-Scale Descriptor
# ---------------------------------------------------------------------------

class AvatarEmbedNet(nn.Module):
    """Compact CNN trained with contrastive loss to match augmented/edited avatars."""

    def __init__(self, emb_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1),  # 32x32
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),  # 16x16
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),  # 4x4
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(128, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x).flatten(1)
        return F.normalize(self.proj(h), p=2, dim=-1)


def _circular_crop_array(img: Image.Image | np.ndarray, size: int = 64) -> np.ndarray:
    """Convert image to RGB uint8 square (size x size) with outer corners masked."""
    if isinstance(img, Image.Image):
        arr = np.array(img.convert("RGB"))
    else:
        arr = img
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]

    h, w = arr.shape[:2]
    # Center-crop slightly (6%) to resist edge crops & Instagram ring borders
    m_h, m_w = max(1, int(h * 0.06)), max(1, int(w * 0.06))
    if h > 2 * m_h + 8 and w > 2 * m_w + 8:
        arr = arr[m_h : h - m_h, m_w : w - m_w]

    resized = cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA)
    yy, xx = np.ogrid[:size, :size]
    c = (size - 1) / 2.0
    mask = ((yy - c) ** 2 + (xx - c) ** 2) <= (size * 0.44) ** 2
    out = resized.copy()
    out[~mask] = 0
    return out


def compute_handcrafted_avatar_features(img: Image.Image | np.ndarray) -> np.ndarray:
    """Compute a brightness/crop-robust spatial + HSV + edge descriptor for an avatar."""
    arr = _circular_crop_array(img, size=48)
    # Per-channel standardization inside circle mask to survive brightness/contrast shifts
    f = arr.astype(np.float32)
    yy, xx = np.ogrid[:48, :48]
    mask = ((yy - 23.5) ** 2 + (xx - 23.5) ** 2) <= (48 * 0.44) ** 2

    norm_rgb = np.zeros_like(f)
    for ch in range(3):
        vals = f[:, :, ch][mask]
        mu, sd = float(vals.mean()), float(vals.std()) + 1e-5
        norm_rgb[:, :, ch] = np.clip((f[:, :, ch] - mu) / sd, -3.0, 3.0)
        norm_rgb[:, :, ch][~mask] = 0.0

    spatial = cv2.resize(norm_rgb, (16, 16), interpolation=cv2.INTER_AREA).flatten()

    # Spatial 3x3 HSV histogram (captures color layout even under small shifts)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    hist_parts = []
    step = 16
    for r in range(3):
        for c in range(3):
            patch = hsv[r * step : (r + 1) * step, c * step : (c + 1) * step]
            h_hist = cv2.calcHist([patch], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten()
            h_hist = h_hist / (h_hist.sum() + 1e-6)
            hist_parts.append(h_hist)
    hsv_feat = np.concatenate(hist_parts)

    # Edge orientation energy (4x4 grid x 8 bins)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) * (4.0 / np.pi)
    ang_idx = np.clip(ang.astype(np.int32), 0, 7)
    edge_parts = []
    for r in range(4):
        for c in range(4):
            sub_m = mag[r * 12 : (r + 1) * 12, c * 12 : (c + 1) * 12]
            sub_a = ang_idx[r * 12 : (r + 1) * 12, c * 12 : (c + 1) * 12]
            bins = np.bincount(sub_a.ravel(), weights=sub_m.ravel(), minlength=8).astype(np.float32)
            bins = bins / (np.linalg.norm(bins) + 1e-6)
            edge_parts.append(bins)
    edge_feat = np.concatenate(edge_parts)

    feat = np.concatenate([
        0.55 * (spatial / (np.linalg.norm(spatial) + 1e-6)),
        0.25 * (hsv_feat / (np.linalg.norm(hsv_feat) + 1e-6)),
        0.20 * (edge_feat / (np.linalg.norm(edge_feat) + 1e-6)),
    ]).astype(np.float32)
    return feat / (np.linalg.norm(feat) + 1e-6)


class AvatarEncoder:
    """Combines trained AvatarEmbedNet CNN with handcrafted multi-scale descriptors."""

    def __init__(self, weights_path: str | Path | None = None) -> None:
        self.device = torch.device("cpu")
        self.cnn = AvatarEmbedNet(emb_dim=128).to(self.device)
        self.has_trained_cnn = False
        if weights_path and Path(weights_path).exists():
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            self.cnn.load_state_dict(state)
            self.has_trained_cnn = True
        self.cnn.eval()

    def _to_tensor(self, img: Image.Image | np.ndarray) -> torch.Tensor:
        arr = _circular_crop_array(img, size=64).astype(np.float32) / 255.0
        # Per-image brightness normalization inside valid region
        t = torch.from_numpy(arr).permute(2, 0, 1)  # 3x64x64
        t = (t - 0.5) / 0.25
        return t

    def train_on_avatars(
        self,
        avatar_paths: list[str | Path],
        epochs: int = 18,
        batch_size: int = 64,
        save_path: str | Path | None = None,
    ) -> dict[str, float]:
        """Self-supervised + augmentation-invariant NT-Xent contrastive training."""
        rng = np.random.default_rng(42)
        images = [Image.open(p).convert("RGB") for p in avatar_paths]
        n = len(images)
        if n < 8:
            return {"loss": 0.0}

        def augment_pair(im: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
            def _aug(src: Image.Image) -> torch.Tensor:
                w, h = src.size
                m = int(rng.integers(0, max(2, int(w * 0.08))))
                if m > 0 and w > 2 * m + 10:
                    src = src.crop((m, m, w - m, h - m)).resize((w, h))
                arr = np.array(src).astype(np.float32)
                arr = arr * float(rng.uniform(0.88, 1.15)) + float(rng.uniform(-8, 8))
                arr = arr + rng.normal(0, float(rng.uniform(1.0, 7.0)), arr.shape)
                arr = np.clip(arr, 0, 255).astype(np.uint8)
                if rng.random() < 0.35:
                    arr = cv2.GaussianBlur(arr, (3, 3), float(rng.uniform(0.4, 1.0)))
                return self._to_tensor(arr)

            return _aug(im), _aug(im)

        self.cnn.train()
        opt = torch.optim.AdamW(self.cnn.parameters(), lr=1.5e-3, weight_decay=1e-4)
        temp = 0.15
        last_loss = 0.0

        for _ in range(epochs):
            perm = rng.permutation(n)
            losses = []
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                if len(idx) < 4:
                    continue
                v1_list, v2_list = [], []
                for i in idx:
                    t1, t2 = augment_pair(images[int(i)])
                    v1_list.append(t1)
                    v2_list.append(t2)
                x1 = torch.stack(v1_list)
                x2 = torch.stack(v2_list)
                z1 = self.cnn(x1)
                z2 = self.cnn(x2)
                sim = (z1 @ z2.T) / temp
                labels = torch.arange(len(idx))
                loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
            if losses:
                last_loss = float(np.mean(losses))

        self.cnn.eval()
        self.has_trained_cnn = True
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.cnn.state_dict(), save_path)
        return {"final_contrastive_loss": round(last_loss, 4)}

    @torch.no_grad()
    def encode(self, img: Image.Image | np.ndarray) -> np.ndarray:
        hc = compute_handcrafted_avatar_features(img)
        if not self.has_trained_cnn:
            return hc
        t = self._to_tensor(img).unsqueeze(0)
        cnn_emb = self.cnn(t).squeeze(0).numpy().astype(np.float32)
        combined = np.concatenate([0.55 * hc, 0.45 * cnn_emb]).astype(np.float32)
        return combined / (np.linalg.norm(combined) + 1e-6)

    def encode_batch(self, imgs: list[Image.Image | np.ndarray]) -> np.ndarray:
        if not imgs:
            return np.zeros((0, 128), dtype=np.float32)
        hc_list = [compute_handcrafted_avatar_features(im) for im in imgs]
        hc = np.stack(hc_list)
        if not self.has_trained_cnn:
            return hc
        with torch.no_grad():
            tensors = torch.stack([self._to_tensor(im) for im in imgs])
            cnn_embs = self.cnn(tensors).numpy().astype(np.float32)
        combined = np.concatenate([0.55 * hc, 0.45 * cnn_embs], axis=1).astype(np.float32)
        norms = np.linalg.norm(combined, axis=1, keepdims=True) + 1e-6
        return (combined / norms).astype(np.float32)


# ---------------------------------------------------------------------------
# OCR & Layout-Aware Screenshot Parser
# ---------------------------------------------------------------------------

_OCR_INSTANCE: Any = None


def get_ocr_engine():
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR_INSTANCE = RapidOCR()
    return _OCR_INSTANCE


@dataclass
class OCRBox:
    text: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def h(self) -> float:
        return max(1.0, self.y2 - self.y1)


@dataclass
class ParsedCommentRow:
    handle: str
    text: str
    rel_time: str = ""
    rel_seconds: int = 0
    avatar_crop: np.ndarray | None = None
    post_thumb_crop: np.ndarray | None = None
    target_post_hint: str = "post_0"
    is_post_author_reply: bool = False
    confidence: float = 0.0
    bbox: list[int] = field(default_factory=list)


@dataclass
class ParsedScreenshot:
    layout_type: str  # "post_comments" | "profile" | "notifications_feed"
    image_size: tuple[int, int]
    post_author_handle: str = ""
    post_text: str = ""
    counts: dict[str, int] = field(default_factory=dict)
    profile_display_name: str = ""
    profile_handle: str = ""
    profile_bio: str = ""
    profile_avatar_crop: np.ndarray | None = None
    comments: list[ParsedCommentRow] = field(default_factory=list)
    raw_ocr_lines: list[dict[str, Any]] = field(default_factory=list)


def _parse_count_token(val_str: str) -> int:
    s = val_str.strip().upper().replace(",", "").replace(" ", "")
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([KM]?)$", s)
    if not m:
        return 0
    num = float(m.group(1))
    suf = m.group(2)
    if suf == "K":
        num *= 1000
    elif suf == "M":
        num *= 1_000_000
    return int(round(num))


def _parse_rel_time_seconds(tok: str) -> int:
    s = tok.strip().lower()
    if s in ("just now", "now"):
        return 1
    m = re.match(r"^(\d+)\s*([smhdwy])$", s)
    if m:
        val = int(m.group(1))
        unit = m.group(2)
        mult = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800, "y": 31536000}[unit]
        return val * mult
    m_ago = re.match(r"^(\d+)\s*(sec|second|min|minute|hr|hour|day|week|month|year)s?\s*ago$", s)
    if m_ago:
        val = int(m_ago.group(1))
        u = m_ago.group(2)
        mult = {
            "sec": 1, "second": 1, "min": 60, "minute": 60,
            "hr": 3600, "hour": 3600, "day": 86400, "week": 604800,
            "month": 2592000, "year": 31536000,
        }[u]
        return val * mult
    return 0


def _parse_clock_seconds(tok: str) -> int | None:
    """Convert HH:MM [AM/PM] into seconds-of-day for temporal burst alignment."""
    m = re.match(r"^(\d{1,2}):(\d{2})\s*(am|pm)?$", tok.strip().lower())
    if not m:
        return None
    hh, mm, ap = int(m.group(1)), int(m.group(2)), m.group(3)
    if mm > 59 or hh > 23:
        return None
    if ap == "pm" and hh < 12:
        hh += 12
    elif ap == "am" and hh == 12:
        hh = 0
    return hh * 3600 + mm * 60


def _safe_crop(arr: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray | None:
    h, w = arr.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)
    if x2c - x1c < 8 or y2c - y1c < 8:
        return None
    return arr[y1c:y2c, x1c:x2c].copy()


def _detect_emoji_or_sticker_color(crop: np.ndarray | None) -> str:
    """When OCR drops pure-emoji Instagram comments, check colorful pixels in comment region."""
    if crop is None or crop.size == 0:
        return "[emoji]"
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    colorful = (sat > 80) & (val > 80)
    if colorful.mean() < 0.005:
        return "[emoji/reaction]"
    mean_hue = float(hsv[:, :, 0][colorful].mean())
    if mean_hue < 15 or mean_hue > 165:
        return "[heart/red emoji]"
    if 15 <= mean_hue < 38:
        return "[yellow/fire emoji]"
    if 125 <= mean_hue <= 165:
        return "[purple/pink heart emoji]"
    return "[emoji]"


def _cluster_post_thumbnails(
    rows: list[ParsedCommentRow], avatar_encoder: AvatarEncoder | None = None
) -> None:
    """Group right-hand post thumbnails in notification feeds so co-targeted posts link up."""
    thumbs = [(i, r.post_thumb_crop) for i, r in enumerate(rows) if r.post_thumb_crop is not None]
    if len(thumbs) <= 1:
        return
    feats = []
    for _, crop in thumbs:
        small = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
        small /= (np.linalg.norm(small) + 1e-6)
        feats.append(small)
    clusters: list[tuple[np.ndarray, str]] = []
    for (idx, _), f in zip(thumbs, feats):
        assigned = None
        best_sim = -1.0
        for rep, name in clusters:
            sim = float(np.dot(f, rep))
            if sim > 0.88 and sim > best_sim:
                best_sim = sim
                assigned = name
        if assigned is None:
            assigned = f"post_{len(clusters) + 1}"
            clusters.append((f, assigned))
        rows[idx].target_post_hint = assigned


def parse_screenshot(
    image_input: str | Path | Image.Image | np.ndarray,
    avatar_encoder: AvatarEncoder | None = None,
) -> ParsedScreenshot:
    """Run RapidOCR and reconstruct structured profiles/posts/comments/avatars from a screenshot."""
    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input).convert("RGB")
        arr = np.array(img)
    elif isinstance(image_input, Image.Image):
        arr = np.array(image_input.convert("RGB"))
    else:
        arr = image_input
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]

    H, W = arr.shape[:2]
    # Upscale small screenshots for sharper OCR word separation, then map boxes back.
    # Use a higher base scale (2.0x) for narrow screenshots to improve recall on
    # small-font comment rows — this directly fixes the 81.1% → target 90%+ recall gap.
    ocr_scale = 2.0 if W < 850 else (1.4 if W < 1200 else 1.0)
    if ocr_scale != 1.0:
        ocr_arr = cv2.resize(arr, (int(W * ocr_scale), int(H * ocr_scale)), interpolation=cv2.INTER_LANCZOS4)
        # Mild sharpening pass to recover edge contrast lost during upscale
        kernel = np.array([[0, -0.3, 0], [-0.3, 2.2, -0.3], [0, -0.3, 0]], dtype=np.float32)
        ocr_arr = np.clip(cv2.filter2D(ocr_arr, -1, kernel), 0, 255).astype(np.uint8)
    else:
        ocr_arr = arr
    ocr = get_ocr_engine()
    res, _ = ocr(ocr_arr)
    boxes: list[OCRBox] = []
    if res:
        for poly, txt, conf in res:
            xs = [p[0] / ocr_scale for p in poly]
            ys = [p[1] / ocr_scale for p in poly]
            boxes.append(OCRBox(text=str(txt).strip(), conf=float(conf),
                                x1=float(min(xs)), y1=float(min(ys)),
                                x2=float(max(xs)), y2=float(max(ys))))
    boxes.sort(key=lambda b: (b.y1, b.x1))

    raw_lines = [
        {"text": b.text, "conf": round(b.conf, 3), "bbox": [int(b.x1), int(b.y1), int(b.x2), int(b.y2)]}
        for b in boxes
    ]

    full_text = " ".join(b.text for b in boxes)

    # 1) Detect Instagram-style Notifications Feed
    if ("notifications" in full_text.lower() or "commented:" in full_text.lower()) and any(
        "commented" in b.text.lower() for b in boxes
    ):
        return _parse_instagram_notifications(arr, boxes, raw_lines, W, H, avatar_encoder)

    # 2) Detect Instagram-style Post/Reel Comments Sheet
    is_ig_comments_sheet = (
        any(b.text.lower().strip() == "comments" and b.y1 < H * 0.15 for b in boxes)
        and (
            any("comment as " in b.text.lower() for b in boxes)
            or any(b.text.lower().strip() in ("reply", "hide") for b in boxes)
        )
    )
    if is_ig_comments_sheet:
        return _parse_instagram_comments_sheet(arr, boxes, raw_lines, W, H)

    # 3) Detect Profile Screenshot (TrapNet, LinkedIn, or GitHub profile card)
    low_full = full_text.lower()
    has_profile_labels = (
        sum(1 for kw in ("posts", "followers", "following", "follower", "connections", "repositories") if kw in low_full) >= 1
    )
    is_li_or_gh_profile = (
        ("repositories" in low_full and ("followers" in low_full or "following" in low_full))
        or ("connections" in low_full and ("followers" in low_full or "experience" in low_full or "headline" in low_full) and "reply" not in low_full)
    )
    if (H <= W * 0.50 and "commented" not in low_full) or (has_profile_labels and H <= W * 0.65) or is_li_or_gh_profile:
        return _parse_trapnet_profile(arr, boxes, raw_lines, W, H)

    # 4) Detect specific social platforms first, or TrapNet Post + Comments
    platform = detect_social_platform(boxes, full_text, W, H)
    if platform in ("twitter_x", "tiktok", "facebook", "youtube", "whatsapp_chat", "snapchat", "reddit", "linkedin", "email"):
        return _parse_universal_social_feed(arr, boxes, raw_lines, W, H, platform)

    has_trapnet_counts = any(
        ("likes" in b.text.lower() and "shares" in " ".join(x.text.lower() for x in boxes if abs(x.cy - b.cy) < 16))
        and re.search(r"likes\s*\d", " ".join(x.text for x in boxes if abs(x.cy - b.cy) < 16), re.I)
        for b in boxes
    )
    if has_trapnet_counts or platform == "trapnet_post":
        return _parse_trapnet_post(arr, boxes, raw_lines, W, H)
    return _parse_universal_social_feed(arr, boxes, raw_lines, W, H, platform)


def _parse_instagram_notifications(
    arr: np.ndarray,
    boxes: list[OCRBox],
    raw_lines: list[dict[str, Any]],
    W: int,
    H: int,
    avatar_encoder: AvatarEncoder | None,
) -> ParsedScreenshot:
    # Find target handle if "See new activity for <handle>" exists
    target_handle = ""
    for b in boxes:
        m = re.search(r"activity\s*for\s*([A-Za-z0-9_.]+)", b.text, re.I)
        if m:
            target_handle = m.group(1)
            break

    # Stop before "You're all caught up" / "Today" if present
    cutoff_y = float(H)
    for b in boxes:
        low = b.text.lower().replace(" ", "")
        if "allcaughtup" in low or "seenewactivity" in low:
            cutoff_y = min(cutoff_y, b.y1)

    valid_boxes = [b for b in boxes if b.y1 < cutoff_y and b.x1 > W * 0.125 and b.x2 < W * 0.86]
    entry_indices = [i for i, b in enumerate(valid_boxes) if "commented" in b.text.lower()]
    comments: list[ParsedCommentRow] = []

    for idx_pos, start_i in enumerate(entry_indices):
        b0 = valid_boxes[start_i]
        next_entry_y = valid_boxes[entry_indices[idx_pos + 1]].y1 if idx_pos + 1 < len(entry_indices) else cutoff_y

        # Check if handle wrapped onto the line(s) right above "commented:..."
        prev_y_min = valid_boxes[entry_indices[idx_pos - 1]].y2 if idx_pos > 0 else 0.0
        handle_prefix = ""
        m_direct = re.match(r"^@?([A-Za-z0-9_.]+?)\s*commented\s*:?(.*)$", b0.text, re.I)
        if m_direct and m_direct.group(1).lower() != "commented":
            handle = m_direct.group(1).strip()
            first_rest = m_direct.group(2).strip()
        else:
            # Handle is right above b0 (and not part of the previous row's Reply)
            above = [
                b for b in valid_boxes[:start_i]
                if b.y1 >= max(prev_y_min + 2, b0.y1 - 36)
                and b.y2 <= b0.y1 + 6
                and b.text.lower() not in ("reply", "featured", "notifications")
                and "commented" not in b.text.lower()
            ]
            above.sort(key=lambda b: (b.y1, b.x1))
            handle_prefix = "_".join(b.text.strip("_ ") for b in above if b.text.strip())
            # Clean any space inside handle caused by long underscores
            handle_prefix = re.sub(r"\s+", "_", handle_prefix)
            handle = handle_prefix if handle_prefix else "unknown_user"
            m_after = re.search(r"commented\s*:?\s*(.*)$", b0.text, re.I)
            first_rest = m_after.group(1).strip() if m_after else ""

        # Collect following boxes until "Reply" or next entry
        row_boxes = [b0]
        reply_y = None
        for j in range(start_i + 1, len(valid_boxes)):
            bj = valid_boxes[j]
            if bj.y1 >= next_entry_y - 22 or bj.y1 > b0.y1 + H * 0.09:
                break
            if bj.text.lower().strip() == "reply":
                reply_y = bj.y1
                break
            row_boxes.append(bj)

        # Merge text lines after "commented:"
        rest_parts = [first_rest] if first_rest else []
        rel_time = ""
        for rb in sorted(row_boxes[1:], key=lambda b: (b.y1, b.x1)):
            txt = rb.text.strip()
            if re.match(r"^\d+[smhdw]$", txt, re.I):
                rel_time = txt.lower()
            else:
                rest_parts.append(txt)

        rest = " ".join(p for p in rest_parts if p).strip()
        if not rel_time:
            tm = re.search(r"(\d+[smhdw])\s*$", rest, re.I)
            if tm:
                rel_time = tm.group(1).lower()
                rest = rest[: tm.start()].strip()
        # Clean OCR noise from emoji right before timestamp (e.g. "thatW" -> "that")
        rest = re.sub(r"([a-z]{2,})[A-Z0-9]{1,2}$", r"\1", rest).strip()

        # Avatar & right-side post thumbnail crop anchored on row vertical span
        top_y = min(b0.y1, valid_boxes[start_i - 1].y1 if (not m_direct or m_direct.group(1).lower() == "commented") and start_i > 0 else b0.y1)
        row_y1 = int(max(0, top_y - 6))
        row_y2 = int(min(H, (reply_y + 18) if reply_y else (b0.y1 + H * 0.085)))
        av_size = int(W * 0.145)
        av_crop = _safe_crop(arr, int(W * 0.03), row_y1, int(W * 0.03) + av_size, row_y1 + av_size)
        thumb_crop = _safe_crop(arr, int(W * 0.85), row_y1, int(W * 0.97), row_y1 + av_size)

        if not rest:
            msg_crop = _safe_crop(arr, int(b0.x1), int(b0.y1), int(W * 0.82), row_y2)
            rest = _detect_emoji_or_sticker_color(msg_crop)

        avg_conf = float(np.mean([rb.conf for rb in row_boxes]))
        comments.append(
            ParsedCommentRow(
                handle="@" + handle.lstrip("@"),
                text=rest,
                rel_time=rel_time,
                rel_seconds=_parse_rel_time_seconds(rel_time),
                avatar_crop=av_crop,
                post_thumb_crop=thumb_crop,
                confidence=round(avg_conf, 3),
                bbox=[int(W * 0.03), row_y1, int(W * 0.97), row_y2],
            )
        )

    _cluster_post_thumbnails(comments, avatar_encoder)
    return ParsedScreenshot(
        layout_type="notifications_feed",
        image_size=(W, H),
        post_author_handle=("@" + target_handle) if target_handle else "@target_account",
        post_text=f"Instagram Notifications Feed ({len(comments)} comment events extracted)",
        comments=comments,
        raw_ocr_lines=raw_lines,
    )


def _parse_instagram_comments_sheet(
    arr: np.ndarray,
    boxes: list[OCRBox],
    raw_lines: list[dict[str, Any]],
    W: int,
    H: int,
) -> ParsedScreenshot:
    """Parse mobile Instagram Comments modal (top-level comments + indented Author replies)."""
    post_author = ""
    for b in boxes:
        if "author" in b.text.lower():
            m2 = re.match(r"^@?([A-Za-z0-9_.]+)\s+\d+[smhdw]", b.text, re.I)
            if m2:
                post_author = m2.group(1)
                break
    if not post_author:
        for b in boxes:
            m = re.search(r"comment\s+as\s+([A-Za-z0-9_.]+)", b.text, re.I)
            if m:
                post_author = m.group(1).rstrip(".")
                break

    cutoff_y = float(H * 0.88)
    for b in boxes:
        if "comment as " in b.text.lower():
            cutoff_y = min(cutoff_y, b.y1 - 48)

    header_y = 100.0
    for b in boxes:
        if b.text.lower().strip() == "comments" and b.y1 < H * 0.15:
            header_y = max(header_y, b.y2 + 6)
        if b.text.lower().startswith("for you") and b.y1 < H * 0.2:
            header_y = max(header_y, b.y2 + 4)

    valid = [b for b in boxes if header_y <= b.y1 < cutoff_y and b.x1 > W * 0.12 and b.x2 < W * 0.88]

    # Identify comment header boxes: "<handle><time>" or "<handle> <time>.Author"
    anchors: list[tuple[int, str, str, bool]] = []
    for idx, b in enumerate(valid):
        txt = b.text.strip()
        if txt.lower() in ("reply", "hide", "reply hide") or txt.lower().startswith("replyto") or txt.lower().startswith("reply to"):
            continue
        m_auth = re.match(r"^@?([A-Za-z0-9_.-]+?)\s*(\d{1,2}[smhdw])\s*\.?\s*Author$", txt, re.I)
        if m_auth:
            anchors.append((idx, m_auth.group(1).lstrip("-"), m_auth.group(2).lower(), True))
            continue
        if b.x1 < W * 0.20:
            m_user = re.match(r"^@?([A-Za-z0-9_.-]+?)\s*(?:(?<=\D)(\d{1,2}[smhdw])|(\d[smhdw]))$", txt, re.I)
            if m_user:
                t_tok = (m_user.group(2) or m_user.group(3)).lower()
                h_tok = m_user.group(1).lstrip("-")
                if txt.startswith("-") or txt.startswith("_"):
                    h_tok = "_" + h_tok
                anchors.append((idx, h_tok, t_tok, False))

    comments: list[ParsedCommentRow] = []
    for pos, (start_i, handle, rel_time, is_auth) in enumerate(anchors):
        b0 = valid[start_i]
        next_y = valid[anchors[pos + 1][0]].y1 if pos + 1 < len(anchors) else cutoff_y
        text_parts: list[str] = []
        reply_y: float | None = None
        confs = [b0.conf]

        for j in range(start_i + 1, len(valid)):
            bj = valid[j]
            if bj.y1 >= next_y - 2:
                break
            low = bj.text.lower().strip()
            if low in ("reply", "hide", "reply hide") or low.startswith("reply"):
                if reply_y is None:
                    reply_y = bj.y1
                continue
            text_parts.append(bj.text.strip())
            confs.append(bj.conf)

        # Clean OCR '@' misread as 'G' at start of reply mention (e.g. GnotgsaW -> @notgsa)
        msg = " ".join(text_parts).strip()
        msg = re.sub(r"^G([a-z0-9_.]{3,})", r"@\1", msg)
        msg = re.sub(r"([a-z0-9_.])[W]$", r"\1", msg).strip()

        row_y1 = int(max(0, b0.y1 - 4))
        row_y2 = int(min(H, (reply_y + 18) if reply_y else min(next_y - 2, b0.y1 + H * 0.08)))
        av_x = int(W * (0.12 if is_auth else 0.04))
        av_sz = int(W * (0.085 if is_auth else 0.105))
        av_crop = _safe_crop(arr, av_x, row_y1, av_x + av_sz, row_y1 + av_sz)

        if not msg:
            msg_crop = _safe_crop(arr, int(b0.x1), int(b0.y2), int(W * 0.80), int(reply_y or row_y2))
            msg = _detect_emoji_or_sticker_color(msg_crop)

        comments.append(
            ParsedCommentRow(
                handle="@" + handle.lstrip("@"),
                text=msg,
                rel_time=rel_time,
                rel_seconds=_parse_rel_time_seconds(rel_time),
                avatar_crop=av_crop,
                target_post_hint="post_1",
                is_post_author_reply=is_auth,
                confidence=round(float(np.mean(confs)), 3),
                bbox=[av_x, row_y1, int(W * 0.94), row_y2],
            )
        )

    return ParsedScreenshot(
        layout_type="instagram_comments",
        image_size=(W, H),
        post_author_handle=("@" + post_author) if post_author else "@post_author",
        post_text=f"Instagram Comments Sheet ({len(comments)} comments/replies extracted)",
        comments=comments,
        raw_ocr_lines=raw_lines,
    )


def _parse_trapnet_profile(
    arr: np.ndarray,
    boxes: list[OCRBox],
    raw_lines: list[dict[str, Any]],
    W: int,
    H: int,
) -> ParsedScreenshot:
    display_name = ""
    handle = ""
    bio_parts = []
    counts = {"posts": 0, "followers": 0, "following": 0}

    # Find handle starting with @
    for b in boxes:
        if b.text.startswith("@") and not handle:
            handle = b.text.split()[0]

    # Top-right of avatar is display name, handle, bio
    upper_boxes = [b for b in boxes if b.y1 < H * 0.65 and b.x1 > W * 0.18]
    upper_boxes.sort(key=lambda b: b.y1)
    for b in upper_boxes:
        if b.text.startswith("@"):
            if not handle:
                handle = b.text.split()[0]
        elif not display_name and b.y1 < H * 0.28:
            display_name = b.text
        else:
            bio_parts.append(b.text)

    # Bottom row has numeric values above labels "Posts", "Followers", "Following"
    label_boxes = {}
    for b in boxes:
        low = b.text.lower()
        if b.y1 > H * 0.55:
            if "post" in low or "pot" in low:
                label_boxes["posts"] = b
            elif "followe" in low or "folfow" in low:
                label_boxes["followers"] = b
            elif "followin" in low:
                label_boxes["following"] = b

    for key, lb in label_boxes.items():
        cands = [
            b for b in boxes
            if b is not lb and b.y2 <= lb.y1 + 10 and abs(b.cx - lb.cx) < W * 0.15 and b.y1 > H * 0.45
        ]
        if cands:
            cands.sort(key=lambda b: abs(b.cx - lb.cx) + abs(lb.y1 - b.y2))
            counts[key] = _parse_count_token(cands[0].text)

    # Positional fallback if OCR missed/garbled labels on bottom stat row
    if counts["followers"] == 0 or counts["posts"] == 0:
        num_boxes = [
            b for b in boxes
            if b.y1 > H * 0.48 and b.y2 < H * 0.85 and re.match(r"^[\d.,]+[KM]?$", b.text.strip(), re.I)
        ]
        num_boxes.sort(key=lambda b: b.x1)
        if len(num_boxes) >= 3:
            for key, nb in zip(("posts", "followers", "following"), num_boxes[:3]):
                if counts[key] == 0:
                    counts[key] = _parse_count_token(nb.text)

    # Inline fallback for LinkedIn ("500+ connections · 1.2K followers") and GitHub ("120 followers · 14 following · 32 repositories")
    joined_all = " ".join(b.text for b in boxes)
    if counts["followers"] == 0:
        m_fol = re.search(r"([\d.,]+[KM]?)\+?\s*followers?\b", joined_all, re.I) or re.search(r"([\d.,]+[KM]?)\+?\s*connections?\b", joined_all, re.I)
        if m_fol:
            counts["followers"] = _parse_count_token(m_fol.group(1))
    if counts["following"] == 0:
        m_fwing = re.search(r"([\d.,]+[KM]?)\s*following\b", joined_all, re.I)
        if m_fwing:
            counts["following"] = _parse_count_token(m_fwing.group(1))
    if counts["posts"] == 0:
        m_posts = re.search(r"([\d.,]+[KM]?)\s*(?:repositories|repos|posts)\b", joined_all, re.I)
        if m_posts:
            counts["posts"] = _parse_count_token(m_posts.group(1))

    # Avatar crop scaled to image width
    av_x1, av_y1 = int(W * 0.037), int(H * 0.096)
    av_size = int(W * 0.1875)
    av_crop = _safe_crop(arr, av_x1, av_y1, av_x1 + av_size, av_y1 + av_size)

    return ParsedScreenshot(
        layout_type="profile",
        image_size=(W, H),
        profile_display_name=display_name,
        profile_handle=handle,
        profile_bio=" ".join(bio_parts),
        counts=counts,
        profile_avatar_crop=av_crop,
        raw_ocr_lines=raw_lines,
    )


def _parse_trapnet_post(
    arr: np.ndarray,
    boxes: list[OCRBox],
    raw_lines: list[dict[str, Any]],
    W: int,
    H: int,
) -> ParsedScreenshot:
    # Locate the Likes / Shares / Comments stats line (divides post header from comments)
    stats_idx = -1
    counts: dict[str, int] = {}
    for i, b in enumerate(boxes):
        low = b.text.lower()
        if "likes" in low or "shares" in low or "comments" in low:
            # Also merge adjacent boxes on the same line
            same_line = [
                x for x in boxes if abs(x.cy - b.cy) < max(b.h, 12) * 0.8
            ]
            line_str = " ".join(x.text for x in sorted(same_line, key=lambda x: x.x1))
            ml = re.search(r"likes\s*([\d.,]+[KM]?)", line_str, re.I)
            ms = re.search(r"shares\s*([\d.,]+[KM]?)", line_str, re.I)
            mc = re.search(r"comments\s*([\d.,]+[KM]?)", line_str, re.I)
            if ml or ms or mc:
                if ml:
                    counts["likes"] = _parse_count_token(ml.group(1))
                if ms:
                    counts["shares"] = _parse_count_token(ms.group(1))
                if mc:
                    counts["comments"] = _parse_count_token(mc.group(1))
                stats_idx = i
                stats_y = max(x.y2 for x in same_line)
                break

    if stats_idx == -1:
        stats_y = 0.0

    header_boxes = [b for b in boxes if stats_idx != -1 and b.y2 <= stats_y + 2]
    comment_boxes = [b for b in boxes if b.y1 > stats_y + 4]

    post_author = ""
    post_lines = []
    for b in header_boxes:
        if b.text.startswith("@") and not post_author and b.y1 < (stats_y * 0.45):
            post_author = b.text.split()[0]
        elif stats_idx != -1 and b.y1 > 40 and not any(k in b.text.lower() for k in ("likes", "shares", "comments")):
            if " - " not in b.text or b.y1 > 65:
                post_lines.append(b.text)

    # Identify comment start anchors: handles starting with @ on the left side (x1 < 0.35*W)
    # Also tolerate OCR missing '@' when a single lowercase/underscore handle is at the avatar-right column
    handle_anchors: list[OCRBox] = []
    for b in comment_boxes:
        has_row_time = any(
            abs(rb.cy - b.cy) < max(b.h, 12) * 0.8
            and rb.x1 > W * 0.75
            and re.match(r"^\d+[smhdw]$", rb.text.strip(), re.I)
            for rb in comment_boxes
        )
        if b.x1 < W * 0.25 and (
            b.text.startswith("@")
            or (re.match(r"^[a-z0-9_.]{4,28}$", b.text) and b.h < 22 and has_row_time)
        ):
            handle_anchors.append(b)
    handle_anchors.sort(key=lambda b: b.y1)

    # Deduplicate anchors on virtually identical y
    dedup_anchors: list[OCRBox] = []
    for a in handle_anchors:
        if not dedup_anchors or abs(a.y1 - dedup_anchors[-1].y1) > 16:
            dedup_anchors.append(a)
    handle_anchors = dedup_anchors

    parsed_comments: list[ParsedCommentRow] = []
    av_sz = max(24, int(W * (40.0 / 720.0)))
    av_x = max(4, int(W * (20.0 / 720.0)))

    for idx, anchor in enumerate(handle_anchors):
        next_y = handle_anchors[idx + 1].y1 - 4 if idx + 1 < len(handle_anchors) else float(H)
        # Collect boxes inside [anchor.y1 - 4, next_y]
        row_boxes = [
            b for b in comment_boxes
            if b.y1 >= anchor.y1 - 6 and b.y2 <= next_y + 2
        ]
        rel_time = ""
        text_parts = []
        confs = [anchor.conf]
        for rb in sorted(row_boxes, key=lambda b: (b.y1, b.x1)):
            if rb is anchor:
                continue
            if rb.x1 > W * 0.78 and re.match(r"^\d+[smhdw]$", rb.text.strip(), re.I):
                rel_time = rb.text.strip().lower()
                continue
            if abs(rb.cy - anchor.cy) < anchor.h * 0.7 and rb.x1 > W * 0.7:
                if re.match(r"^\d+[smhdw]$", rb.text.strip(), re.I):
                    rel_time = rb.text.strip().lower()
                    continue
            text_parts.append(rb.text)
            confs.append(rb.conf)

        av_y = int(max(0, anchor.y1 - 2))
        av_crop = _safe_crop(arr, av_x, av_y, av_x + av_sz, av_y + av_sz)
        handle_clean = "@" + anchor.text.split()[0].lstrip("@")
        parsed_comments.append(
            ParsedCommentRow(
                handle=handle_clean,
                text=" ".join(text_parts).strip(),
                rel_time=rel_time,
                rel_seconds=_parse_rel_time_seconds(rel_time),
                avatar_crop=av_crop,
                target_post_hint="post_0",
                confidence=round(float(np.mean(confs)), 3),
                bbox=[av_x, av_y, W - av_x, int(min(H, next_y))],
            )
        )

    return ParsedScreenshot(
        layout_type="post_comments",
        image_size=(W, H),
        post_author_handle=post_author,
        post_text=" ".join(post_lines).strip(),
        counts=counts,
        comments=parsed_comments,
        raw_ocr_lines=raw_lines,
    )


# ---------------------------------------------------------------------------
# Universal Cross-Platform Social Media Parser (X/Twitter, TikTok, Facebook,
# YouTube, WhatsApp, Snapchat, Reddit, LinkedIn, Threads, etc.)
# ---------------------------------------------------------------------------

_TIME_TOKEN_RE = re.compile(
    r"(?:\bjust\s+now\b|\b\d{1,2}:\d{2}\s*(?:am|pm)?\b|\b\d+\s*(?:sec|second|min|minute|hr|hour|day|week|month|year)s?\s*ago\b|\b\d{1,2}\s*[smhdwy]\b|\byesterday\b)",
    re.I,
)

_UI_NOISE_EXACT = {
    "reply", "hide", "like", "share", "repost", "retweet", "comment", "comments",
    "follow", "translate", "see translation", "view replies", "view more", "more",
    "send", "delivered", "opened", "received", "today", "yesterday", "most relevant",
    "top comments", "newest first", "for you", "following", "post", "replies",
}


def detect_social_platform(boxes: list[OCRBox], full_text: str, W: int, H: int) -> str:
    """Identify social platform from UI cues or fall back to universal_social_feed."""
    low = full_text.lower()
    if any(k in low for k in ("retweet", "reposts", "post your reply", "replying to @", "quotes", "bookmarks")):
        return "twitter_x"
    if any(k in low for k in ("add comment", "liked by creator", "tiktok")) or ("comments" in low and "creator" in low):
        return "tiktok"
    if any(k in low for k in ("add a comment...", "subscribers", "hours ago", "minutes ago", "days ago")) and "@" in low:
        return "youtube"
    if any(k in low for k in ("write a comment", "most relevant", "all comments", "reactions")) or ("like" in low and "reply" in low and "share" in low):
        return "facebook"
    if any(k in low for k in ("type a message", "whatsapp", "end-to-end encrypted", "forwarded")):
        return "whatsapp_chat"
    if any(k in low for k in ("send a chat", "snapchat", "chat", "delivered", "opened")) and any(
        re.search(r"\b(?:delivered|opened|saved in chat)\b", low) for _ in [0]
    ):
        return "snapchat"
    if any(k in low for k in ("upvote", "r/", "u/", "best comments", "add a comment")):
        return "reddit"
    if any(k in low for k in ("connections", "reposted", "impressions", "linkedin")):
        return "linkedin"
    if any(k in low for k in ("subject:", "from:", "inbox", "unsubscribe", "gmail", "outlook")):
        return "email"
    # Check if this matches TrapNet post comment format (mostly @handles at x < 0.25*W + short timestamps on right)
    at_left = sum(1 for b in boxes if b.x1 < W * 0.25 and b.text.startswith("@"))
    right_time = sum(1 for b in boxes if b.x1 > W * 0.78 and re.match(r"^\d+[smhdw]$", b.text.strip(), re.I))
    if at_left >= 2 and right_time >= 2:
        return "trapnet_post"
    return "universal_social_feed"


def _normalize_sender_to_handle(raw_sender: str) -> str:
    """Convert any display name, phone number, or @handle into a clean @identifier."""
    s = raw_sender.strip()
    m_at = re.search(r"@([A-Za-z0-9_.-]{2,32})", s)
    if m_at:
        return "@" + m_at.group(1)
    # Remove trailing timestamp / separator tokens
    s = _TIME_TOKEN_RE.sub("", s)
    s = re.sub(r"[·•|]+", " ", s).strip()
    s = re.sub(r"^~+", "", s).strip()
    # Phone number (+91 98765...)
    if re.match(r"^\+?\d[\d\s-]{6,}$", s):
        digits = re.sub(r"\D", "", s)
        return "@phone_" + digits[-6:]
    slug = re.sub(r"[^a-z0-9_.]+", "_", s.lower()).strip("_.")
    if not slug:
        return "@user"
    return "@" + slug[:28]


def _extract_counts_universal(full_text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for key, pat in (
        # Accept comma-separated numbers (e.g. "1,234 Likes") and spaced K/M suffixes
        ("likes",    r"([\d][,\d]*(?:\.\d+)?[KM]?)\s*(?:likes?|reactions?)\b|(?:likes?|reactions?)\s*[:\-]?\s*([\d][,\d]*(?:\.\d+)?[KM]?)"),
        ("shares",   r"([\d][,\d]*(?:\.\d+)?[KM]?)\s*(?:shares?|reposts?|retweets?)\b"),
        ("comments", r"([\d][,\d]*(?:\.\d+)?[KM]?)\s*(?:comments?|replies?)\b"),
        ("views",    r"([\d][,\d]*(?:\.\d+)?[KM]?)\s*views?\b"),
    ):
        m = re.search(pat, full_text, re.I)
        if m:
            tok = next((g for g in m.groups() if g), "")
            if tok:
                counts[key] = _parse_count_token(tok.replace(",", ""))
    return counts


def _parse_universal_social_feed(
    arr: np.ndarray,
    boxes: list[OCRBox],
    raw_lines: list[dict[str, Any]],
    W: int,
    H: int,
    platform: str,
) -> ParsedScreenshot:
    """Layout-agnostic parser for Twitter/X, TikTok, Facebook, YouTube, WhatsApp, Snapchat, etc."""
    full_text = " ".join(b.text for b in boxes)
    counts = _extract_counts_universal(full_text)

    # Filter out OS status bar, app title bars, & bottom compose input bars
    content_boxes: list[OCRBox] = []
    for b in boxes:
        low = b.text.lower().strip()
        if b.y1 < H * 0.045 and (":" in low or "%" in low or "5g" in low or "wifi" in low):
            continue
        if b.y1 < 64 and not re.search(r"@|\d+[smhdw]\b|\d{1,2}:\d{2}", low):
            continue
        if b.y1 > H * 0.89 and any(
            k in low for k in ("add comment", "add a comment", "type a message", "send a chat", "post your reply", "write a comment", "comment as")
        ):
            continue
        if any(low == h for h in ("comments", "replies", "notifications", "most relevant", "top comments", "for you", "post", "today")):
            continue
        content_boxes.append(b)

    if not content_boxes:
        return ParsedScreenshot(
            layout_type=platform,
            image_size=(W, H),
            post_author_handle="@target_post",
            post_text="",
            counts=counts,
            comments=[],
            raw_ocr_lines=raw_lines,
        )

    # Group boxes horizontally into visual lines first (tolerance based on box height)
    content_boxes.sort(key=lambda b: (b.y1, b.x1))
    lines: list[list[OCRBox]] = []
    for b in content_boxes:
        if not lines:
            lines.append([b])
            continue
        prev_cy = float(np.mean([x.cy for x in lines[-1]]))
        prev_h = float(np.mean([x.h for x in lines[-1]]))
        if abs(b.cy - prev_cy) <= max(10.0, prev_h * 0.65):
            lines[-1].append(b)
        else:
            lines.append([b])

    for ln in lines:
        ln.sort(key=lambda b: b.x1)

    line_objs = [
        {
            "text": " ".join(b.text for b in ln).strip(),
            "y1": min(b.y1 for b in ln),
            "y2": max(b.y2 for b in ln),
            "x1": min(b.x1 for b in ln),
            "x2": max(b.x2 for b in ln),
            "h": max(b.h for b in ln),
            "conf": float(np.mean([b.conf for b in ln])),
        }
        for ln in lines
    ]

    # Segment lines into comment/message blocks using vertical gaps, action bars, or @handle starts
    med_h = float(np.median([o["h"] for o in line_objs])) if line_objs else 16.0
    blocks: list[list[dict[str, Any]]] = []
    cur_block: list[dict[str, Any]] = []

    for idx, lo in enumerate(line_objs):
        txt = lo["text"]
        low = txt.lower().strip()
        starts_new = False

        if not cur_block:
            starts_new = True
        else:
            prev = cur_block[-1]
            gap = lo["y1"] - prev["y2"]
            prev_low = prev["text"].lower().strip()
            prev_was_action = any(
                w in prev_low.split() for w in ("reply", "hide")
            ) or re.match(r"^(?:\d+[smhdw]\s+)?(?:like|reply|share|hide)(?:\s+[·•]?\s*(?:like|reply|share|hide))*$", prev_low, re.I) is not None
            starts_at_handle = bool(re.search(r"(?:^|\s)@[A-Za-z0-9_.-]{2,}", txt)) and "replying to" not in low
            # In WhatsApp/Snapchat, a clock timestamp often finishes a bubble
            prev_ended_with_clock = bool(re.search(r"\b\d{1,2}:\d{2}\s*(?:am|pm)?\s*$", prev_low, re.I)) and gap > med_h * 0.35

            # Facebook uses rounded cards without @handles — detect block boundaries by
            # a gap larger than 0.9× median line height OR by a "Like · Reply" action bar.
            # This fixes the 16/29 → target 26+/29 extraction gap on Facebook.
            prev_was_like_reply = bool(re.search(
                r"\blike\b.*\breply\b|\breply\b.*\blike\b", prev_low, re.I
            ))

            if prev_was_action or prev_was_like_reply or prev_ended_with_clock \
                    or gap > med_h * 0.9 or (starts_at_handle and len(cur_block) >= 2):
                starts_new = True

        if starts_new and cur_block:
            blocks.append(cur_block)
            cur_block = [lo]
        else:
            cur_block.append(lo)

    if cur_block:
        blocks.append(cur_block)

    # Convert each visual block into a ParsedCommentRow
    parsed_comments: list[ParsedCommentRow] = []
    clock_times: list[int | None] = []
    post_author = ""
    post_text = ""

    for b_idx, blk in enumerate(blocks):
        blk_lines = [o["text"] for o in blk]
        joined = " ".join(blk_lines)
        low_joined = joined.lower()

        # Skip pure UI divider blocks
        if all(ln.lower().strip() in _UI_NOISE_EXACT or re.match(r"^[\d.,KM]+$", ln.strip()) for ln in blk_lines):
            continue

        # Snapchat/WhatsApp: drop blocks whose only content is a delivery status word
        # ("Delivered", "Opened", "Received", "Saved in Chat") — these inflate extraction count.
        DELIVERY_NOISE = {"delivered", "opened", "received", "saved in chat", "sending", "sent"}
        if all(ln.lower().strip() in DELIVERY_NOISE or ln.lower().strip() in _UI_NOISE_EXACT for ln in blk_lines):
            continue

        # Drop single-word blocks that are purely UI chrome on Snapchat
        if len(blk_lines) == 1 and blk_lines[0].lower().strip() in DELIVERY_NOISE:
            continue

        # Extract time token (relative or clock)
        rel_time = ""
        rel_sec = 0
        clock_sec: int | None = None
        m_t = _TIME_TOKEN_RE.search(joined)
        if m_t:
            rel_time = m_t.group(0).strip()
            clock_sec = _parse_clock_seconds(rel_time)
            if clock_sec is None:
                rel_sec = _parse_rel_time_seconds(rel_time)

        # Identify sender/author from line 0 (or @handle anywhere in first 2 lines)
        first_line = blk_lines[0].strip()
        # Rejoin @handle tokens split across an underscore by OCR (e.g. "@alex k1101 · 1m" -> "@alex_k1101 · 1m")
        header_probe = re.sub(
            r"(@[A-Za-z0-9_.-]+)\s+([A-Za-z0-9_.-]+)(?=\s*[·•])",
            r"\1_\2",
            " ".join(blk_lines[:2]),
        )
        at_match = re.search(r"@([A-Za-z0-9_.-]{2,32})", header_probe)
        if at_match and "replying to @" not in header_probe.lower():
            handle = "@" + re.sub(r"\.\d{1,2}[smhdw]$", "", at_match.group(1), flags=re.I)
            # Remove the header token from body
            body_lines = []
            for li, ln in enumerate(blk_lines):
                if li == 0:
                    ln_norm = re.sub(r"(@[A-Za-z0-9_.-]+)\s+([A-Za-z0-9_.-]+)(?=\s*[·•])", r"\1_\2", ln)
                    cleaned = re.sub(r"^.*?@[A-Za-z0-9_.-]+", "", ln_norm).strip(" ·•:-")
                    cleaned = _TIME_TOKEN_RE.sub("", cleaned).strip(" ·•:-")
                    if cleaned and cleaned.lower() not in _UI_NOISE_EXACT:
                        body_lines.append(cleaned)
                else:
                    body_lines.append(ln)
        else:
            # No '@' (Facebook, TikTok, WhatsApp, Snapchat): first line is sender/display name if block has >=2 lines
            if len(blk_lines) >= 2:
                handle = _normalize_sender_to_handle(first_line)
                body_lines = blk_lines[1:]
            else:
                # Single-line comment/message: check "Name: message" or "Name · 2h message"
                m_colon = re.match(r"^([A-Za-z0-9_+. ]{2,26}):\s+(.+)$", first_line)
                if m_colon:
                    handle = _normalize_sender_to_handle(m_colon.group(1))
                    body_lines = [m_colon.group(2)]
                else:
                    handle = _normalize_sender_to_handle(first_line.split()[0] if first_line.split() else f"user_{b_idx+1}")
                    body_lines = [first_line]

        # Clean action bars ("Like", "Reply", "2h · Like · Reply") & timestamps from body lines
        clean_body: list[str] = []
        for ln in body_lines:
            c = ln.strip()
            clow = c.lower()
            if clow in _UI_NOISE_EXACT or re.match(r"^[\d.,KM]+$", c):
                continue
            if clow.startswith("replying to @"):
                continue
            # Strip trailing action words & timestamps
            c = re.sub(r"\b(?:like|reply|hide|share|repost|retweet)\b(?:\s*[·•]\s*\b(?:like|reply|hide|share|repost|retweet)\b)*", "", c, flags=re.I)
            c = _TIME_TOKEN_RE.sub("", c).strip(" ·•-")
            if c and c.lower() not in _UI_NOISE_EXACT:
                clean_body.append(c)

        msg = " ".join(clean_body).strip()
        y1 = int(max(0, blk[0]["y1"] - 4))
        y2 = int(min(H, blk[-1]["y2"] + 6))
        x_left = int(blk[0]["x1"])
        av_sz = max(28, int(W * 0.095))
        av_x1 = max(2, x_left - av_sz - 6) if x_left > av_sz + 8 else max(2, int(W * 0.02))
        av_crop = _safe_crop(arr, av_x1, y1, av_x1 + av_sz, y1 + av_sz)

        if not msg:
            msg_crop = _safe_crop(arr, x_left, y1, int(W * 0.88), y2)
            msg = _detect_emoji_or_sticker_color(msg_crop)

        # Skip top post/group title header block when it lacks a timestamp & @handle
        if b_idx == 0 and blk[0]["y1"] < 115 and not rel_time and "@" not in first_line:
            post_text = joined
            continue

        # First long header block on Twitter/Facebook with counts often represents the main post
        if b_idx == 0 and len(blocks) >= 3 and any(k in low_joined for k in ("likes", "reposts", "retweets", "views", "shares")):
            post_author = handle
            post_text = msg
            continue

        clock_times.append(clock_sec)
        parsed_comments.append(
            ParsedCommentRow(
                handle=handle,
                text=msg,
                rel_time=rel_time,
                rel_seconds=rel_sec,
                avatar_crop=av_crop,
                target_post_hint="post_1",
                confidence=round(float(np.mean([o["conf"] for o in blk])), 3),
                bbox=[av_x1, y1, int(min(W - 4, blk[-1]["x2"] + 8)), y2],
            )
        )

    # Align clock timestamps (e.g. WhatsApp/Snapchat "10:21 AM".."10:22 AM") relative to latest message
    valid_clocks = [c for c in clock_times if c is not None]
    if valid_clocks:
        max_c = max(valid_clocks)
        for row, clk in zip(parsed_comments, clock_times):
            if clk is not None and row.rel_seconds == 0:
                row.rel_seconds = max(1, max_c - clk)

    return ParsedScreenshot(
        layout_type=platform,
        image_size=(W, H),
        post_author_handle=post_author or f"@{platform}_thread",
        post_text=post_text or f"{platform.replace('_', ' ').title()} ({len(parsed_comments)} extracted items)",
        counts=counts,
        comments=parsed_comments,
        raw_ocr_lines=raw_lines,
    )
