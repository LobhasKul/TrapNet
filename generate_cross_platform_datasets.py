"""Cross-Platform Synthetic Dataset & Realistic Screenshot Generator for TrapNet.

Generates labeled synthetic datasets and platform-authentic screenshots for:
  - Facebook (comment threads with Like / Reply / Most relevant)
  - WhatsApp (group chat bubbles with phone numbers, ~names, and AM/PM burst times)
  - Instagram (Notifications feed & Comments sheet)
  - Twitter / X (threads with Reposts, Likes, Views, @handles, and reply bursts)
  - Snapchat (group chat feed with Delivered/Opened cues and sender tags)

Outputs per-platform folders under TrapNet_CrossPlatform/<platform>/ with:
  accounts.csv, posts.csv, comments.csv, ground_truth.json, images/*.png
and evaluates TrapNetModel end-to-end across all five platforms.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from trapnet.pipeline import TrapNetModel

ROOT = Path(__file__).resolve().parent
OUT_ROOT = ROOT / "TrapNet_CrossPlatform"

FIRST = "Aarav Priya Rohan Ananya Kabir Diya Meera Vikram Zoe Leo Nora Omar Sana Maya Kiran Ruby Sam Tara Uma Ravi Isla Ethan Mia".split()
LAST = "Patel Sharma Khan Gupta Nair Singh Rao Verma Joshi Kapoor Iyer Mehta Das Bose Clark Walker Young Green Baker Cook".split()

ORGANIC_OPEN = ["Love this.", "Great perspective.", "Interesting take.", "Really helpful.", "Nice breakdown.", "So clean.", "Well explained."]
ORGANIC_MID = ["I tested this last week and it worked smoothly.", "Curious how this scales next quarter.", "My team was just discussing this topic.", "Appreciate the clear examples here.", "This matches what we observed too.", "Would love a follow-up post on this."]
ORGANIC_END = ["", " Thanks for sharing!", " Keep it up!", " Cheers!", ""]

def _organic_comment(r: random.Random) -> str:
    return f"{r.choice(ORGANIC_OPEN)} {r.choice(ORGANIC_MID)}{r.choice(ORGANIC_END)}".strip()

SPAM_CLUSTERS = {
    "facebook": [
        "Amazing content! Visit my page for free giveaways, link in bio!!",
        "Check our page for daily deals!! Follow for follow guys!!",
    ],
    "whatsapp": [
        "Join link in bio for guaranteed daily giveaway rewards!!",
        "Claim free bonus today via our profile link, limited spots!!",
    ],
    "instagram": [
        "You are amazing! Visit my page for free giveaways!!",
        "So perfect! Check our page for daily deals, follow back!!",
    ],
    "twitter": [
        "Visit my bio for free crypto giveaway!! Instant claim live now!",
        "Check our pinned post for daily airdrop deals, follow back!!",
    ],
    "snapchat": [
        "Free gift link on my profile!! Add back for daily rewards!",
        "Check my story link for free giveaways right now!!",
    ],
}


def _find_font(size: int, bold: bool = False):
    cands = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for p in cands:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _make_avatar(seed: int, size: int = 64) -> Image.Image:
    r = random.Random(seed)
    c1 = np.array([r.randint(50, 225) for _ in range(3)])
    c2 = np.array([r.randint(40, 210) for _ in range(3)])
    g = np.linspace(0, 1, size)[:, None, None]
    arr = np.repeat((c1 * (1 - g) + c2 * g).astype(np.uint8), size, axis=1)
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    skin = r.choice([(255, 220, 185), (235, 185, 145), (195, 145, 105), (145, 95, 65)])
    shirt = tuple(r.randint(40, 210) for _ in range(3))
    d.ellipse((int(size * 0.12), int(size * 0.72), int(size * 0.88), int(size * 1.4)), fill=shirt)
    d.ellipse((int(size * 0.30), int(size * 0.22), int(size * 0.70), int(size * 0.68)), fill=skin)
    return im


def _circle_paste(canvas: Image.Image, av: Image.Image, x: int, y: int, sz: int) -> None:
    im = av.resize((sz, sz))
    m = Image.new("L", (sz, sz), 0)
    ImageDraw.Draw(m).ellipse((0, 0, sz - 1, sz - 1), fill=255)
    canvas.paste(im, (x, y), m)


def _wrap(d: ImageDraw.ImageDraw, text: str, font: Any, max_w: int) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        cand = (cur + " " + w).strip()
        if d.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def _render_facebook(rows: list[dict[str, Any]], av_map: dict[str, Image.Image], out_path: Path, post_title: str) -> None:
    W, H = 680, 140 + len(rows) * 104 + 60
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f_b, f_m, f_s = _find_font(15, True), _find_font(15), _find_font(13)
    d.rectangle((0, 0, W, 52), fill=(24, 119, 242))
    d.text((20, 15), "Facebook  |  Post Comments", font=_find_font(18, True), fill=(255, 255, 255))
    d.text((20, 68), post_title, font=f_b, fill=(28, 30, 33))
    d.text((20, 96), "Most relevant", font=_find_font(14, True), fill=(101, 103, 107))
    d.line((20, 122, W - 20, 122), fill=(228, 230, 235), width=1)
    y = 136
    for row in rows:
        _circle_paste(img, av_map[row["account_id"]], 20, y, 40)
        lines = _wrap(d, row["text"], f_m, W - 120)
        box_h = 30 + len(lines) * 20
        d.rounded_rectangle((70, y, W - 24, y + box_h), radius=14, fill=(240, 242, 245))
        d.text((84, y + 7), row["display_name"], font=f_b, fill=(28, 30, 33))
        ty = y + 27
        for ln in lines:
            d.text((84, ty), ln, font=f_m, fill=(28, 30, 33))
            ty += 20
        d.text((84, y + box_h + 6), f"{row['rel_time']} · Like · Reply", font=f_s, fill=(101, 103, 107))
        y += box_h + 34
    d.rounded_rectangle((20, H - 48, W - 20, H - 14), radius=18, fill=(240, 242, 245))
    d.text((36, H - 39), "Write a comment...", font=f_s, fill=(101, 103, 107))
    img.crop((0, 0, W, max(y + 62, H))).save(out_path)


def _render_whatsapp(rows: list[dict[str, Any]], av_map: dict[str, Image.Image], out_path: Path, group_name: str) -> None:
    W, H = 640, 130 + len(rows) * 102 + 64
    img = Image.new("RGB", (W, H), (239, 234, 226))
    d = ImageDraw.Draw(img)
    f_b, f_m, f_s = _find_font(14, True), _find_font(15), _find_font(12)
    d.rectangle((0, 0, W, 56), fill=(7, 94, 84))
    d.text((20, 16), f"{group_name} - WhatsApp", font=_find_font(17, True), fill=(255, 255, 255))
    d.rounded_rectangle((W // 2 - 42, 68, W // 2 + 42, 90), radius=8, fill=(225, 243, 251))
    d.text((W // 2 - 20, 72), "Today", font=f_s, fill=(84, 101, 111))
    y = 104
    for idx, row in enumerate(rows):
        _circle_paste(img, av_map[row["account_id"]], 16, y + 4, 34)
        lines = _wrap(d, row["text"], f_m, W - 130)
        box_h = 34 + len(lines) * 20 + 18
        fill = (217, 253, 211) if idx % 3 == 2 and not row["is_bot"] else (255, 255, 255)
        d.rounded_rectangle((60, y, W - 28, y + box_h), radius=12, fill=fill)
        sender_col = (217, 70, 39) if row["is_bot"] else (15, 118, 110)
        d.text((74, y + 7), row["sender_label"], font=f_b, fill=sender_col)
        ty = y + 28
        for ln in lines:
            d.text((74, ty), ln, font=f_m, fill=(17, 27, 33))
            ty += 20
        d.text((W - 96, y + box_h - 19), row["clock_time"], font=f_s, fill=(102, 119, 129))
        y += box_h + 14
    d.rounded_rectangle((20, y + 10, W - 20, y + 46), radius=20, fill=(255, 255, 255))
    d.text((38, y + 20), "Type a message", font=f_s, fill=(102, 119, 129))
    img.crop((0, 0, W, y + 60)).save(out_path)


def _render_twitter(rows: list[dict[str, Any]], av_map: dict[str, Image.Image], out_path: Path, post_title: str) -> None:
    W, H = 680, 150 + len(rows) * 102 + 58
    img = Image.new("RGB", (W, H), (15, 20, 25))
    d = ImageDraw.Draw(img)
    f_b, f_m, f_s = _find_font(15, True), _find_font(15), _find_font(13)
    d.text((20, 16), "Post", font=_find_font(18, True), fill=(247, 249, 249))
    d.text((20, 48), post_title, font=f_m, fill=(231, 233, 234))
    d.text((20, 82), "142 Reposts    618 Likes    24K Views", font=f_s, fill=(113, 118, 123))
    d.line((0, 108, W, 108), fill=(47, 51, 54), width=1)
    y = 122
    for row in rows:
        _circle_paste(img, av_map[row["account_id"]], 20, y, 42)
        d.text((74, y), f"{row['display_name']}  @{row['handle']} · {row['rel_time']}", font=f_b, fill=(231, 233, 234))
        ty = y + 23
        for ln in _wrap(d, row["text"], f_m, W - 96):
            d.text((74, ty), ln, font=f_m, fill=(231, 233, 234))
            ty += 20
        d.text((74, ty + 4), "Reply    Repost    Like", font=f_s, fill=(113, 118, 123))
        y = max(y + 58, ty + 28)
        d.line((0, y - 6, W, y - 6), fill=(47, 51, 54), width=1)
    d.text((20, y + 10), "Post your reply", font=f_m, fill=(113, 118, 123))
    img.crop((0, 0, W, y + 48)).save(out_path)


def _render_instagram(rows: list[dict[str, Any]], av_map: dict[str, Image.Image], out_path: Path, target_handle: str) -> None:
    W, H = 470, 120 + len(rows) * 98 + 54
    img = Image.new("RGB", (W, H), (12, 16, 20))
    d = ImageDraw.Draw(img)
    f_b, f_m, f_s = _find_font(15, True), _find_font(15), _find_font(13)
    d.text((20, 18), "Notifications", font=_find_font(19, True), fill=(245, 245, 245))
    d.text((20, 52), "Featured", font=f_b, fill=(200, 205, 210))
    y = 84
    for row in rows:
        _circle_paste(img, av_map[row["account_id"]], 16, y, 44)
        joined = f"{row['handle']} commented: {row['text']} {row['rel_time']}"
        ty = y + 2
        for ln in _wrap(d, joined, f_m, W - 150):
            d.text((82, ty), ln, font=f_m, fill=(240, 242, 245))
            ty += 20
        d.text((82, ty + 2), "Reply", font=f_s, fill=(150, 155, 165))
        d.rounded_rectangle((W - 56, y + 2, W - 16, y + 42), radius=6, fill=(75, 105, 135))
        y = max(y + 62, ty + 28)
    d.text((20, y + 10), f"See new activity for {target_handle}", font=f_s, fill=(96, 165, 250))
    img.crop((0, 0, W, y + 42)).save(out_path)


def _render_snapchat(rows: list[dict[str, Any]], av_map: dict[str, Image.Image], out_path: Path, group_name: str) -> None:
    W, H = 620, 120 + len(rows) * 96 + 60
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f_b, f_m, f_s = _find_font(14, True), _find_font(15), _find_font(12)
    d.rectangle((0, 0, W, 52), fill=(255, 252, 0))
    d.text((20, 15), f"{group_name}  ·  Delivered", font=_find_font(17, True), fill=(15, 15, 15))
    y = 70
    for row in rows:
        _circle_paste(img, av_map[row["account_id"]], 18, y + 4, 36)
        bar_col = (242, 60, 87) if row["is_bot"] else (14, 165, 233)
        d.text((64, y), f"@{row['handle']}   {row['clock_time']}", font=f_b, fill=bar_col)
        lines = _wrap(d, row["text"], f_m, W - 96)
        ty = y + 22
        d.rectangle((64, ty, 67, ty + len(lines) * 20), fill=bar_col)
        for ln in lines:
            d.text((76, ty), ln, font=f_m, fill=(22, 22, 24))
            ty += 20
        y = ty + 18
    d.rounded_rectangle((20, y + 10, W - 20, y + 46), radius=18, fill=(242, 242, 245))
    d.text((38, y + 20), "Send a chat", font=f_s, fill=(115, 115, 125))
    img.crop((0, 0, W, y + 60)).save(out_path)


def generate_all_platforms(seed: int = 303) -> dict[str, Any]:
    rng = random.Random(seed)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    model = TrapNetModel.load(ROOT / "models")
    summary: dict[str, Any] = {}

    platforms = ["facebook", "whatsapp", "instagram", "twitter", "snapchat"]
    for p_idx, plat in enumerate(platforms):
        pdir = OUT_ROOT / plat
        (pdir / "images").mkdir(parents=True, exist_ok=True)
        (pdir / "avatars").mkdir(parents=True, exist_ok=True)

        accounts: list[dict[str, Any]] = []
        av_map: dict[str, Image.Image] = {}

        # 18 organic accounts + 10 coordinated bots (across 2 clusters) per platform
        organics = []
        for i in range(18):
            f, l = rng.choice(FIRST), rng.choice(LAST)
            aid = f"{plat[:2]}_u{i:03d}"
            handle = f"{f.lower()}.{l.lower()}{rng.randint(1, 99)}"
            dn = f"{f} {l}"
            av = _make_avatar(seed * 100 + p_idx * 1000 + i)
            av.save(pdir / "avatars" / f"{aid}.png")
            av_map[aid] = av
            acc = {
                "account_id": aid, "handle": handle, "display_name": dn,
                "phone": f"+91 98{rng.randint(100,999)} {rng.randint(10000,99999)}",
                "is_bot": 0, "cluster_id": -1,
            }
            accounts.append(acc)
            organics.append(acc)

        bots = []
        shared_bot_av = _make_avatar(seed * 999 + p_idx)
        for j in range(10):
            f = rng.choice(FIRST).lower()
            aid = f"{plat[:2]}_b{j:03d}"
            handle = f"{f}_promo_{rng.randint(100, 999)}"
            dn = f"{f.title()} Deals"
            av = shared_bot_av if j < 5 else _make_avatar(seed * 700 + p_idx * 50 + j)
            av.save(pdir / "avatars" / f"{aid}.png")
            av_map[aid] = av
            acc = {
                "account_id": aid, "handle": handle, "display_name": dn,
                "phone": f"+91 99{rng.randint(100,999)} {rng.randint(10000,99999)}",
                "is_bot": 1, "cluster_id": 0 if j < 5 else 1,
            }
            accounts.append(acc)
            bots.append(acc)

        # Build 4 screenshots per platform: 2 attacked threads + 1 mixed + 1 organic control
        posts_rows = []
        comments_rows = []
        shot_files: list[Path] = []
        shot_truth: dict[str, dict[str, int]] = {}

        for s_idx in range(4):
            pid = f"{plat[:2]}_p{s_idx:02d}"
            is_attacked = s_idx < 3
            thread_rows: list[dict[str, Any]] = []
            if is_attacked:
                c_grp = 0 if s_idx in (0, 2) else 1
                chosen_bots = [b for b in bots if b["cluster_id"] == c_grp]
                spam_txt = SPAM_CLUSTERS[plat][c_grp]
                for k, b in enumerate(chosen_bots):
                    thread_rows.append({
                        "account_id": b["account_id"],
                        "handle": b["handle"],
                        "display_name": b["display_name"],
                        "sender_label": b["phone"],
                        "text": spam_txt,
                        "rel_time": f"{1 + k % 2}m",
                        "clock_time": f"10:{20 + k % 2:02d} AM",
                        "is_bot": 1,
                        "cluster_id": b["cluster_id"],
                    })
            for k, u in enumerate(rng.sample(organics, 3 if is_attacked else 5)):
                thread_rows.append({
                    "account_id": u["account_id"],
                    "handle": u["handle"],
                    "display_name": u["display_name"],
                    "sender_label": u["display_name"],
                    "text": _organic_comment(rng),
                    "rel_time": f"{2 + k * 2}h",
                    "clock_time": f"0{7 + k}:15 AM",
                    "is_bot": 0,
                    "cluster_id": -1,
                })

            img_name = f"{plat}_{'attack' if is_attacked else 'organic'}_{s_idx:02d}.png"
            out_img = pdir / "images" / img_name
            title = f"Community launch update #{s_idx + 1} on {plat.title()}"
            if plat == "facebook":
                _render_facebook(thread_rows, av_map, out_img, title)
            elif plat == "whatsapp":
                _render_whatsapp(thread_rows, av_map, out_img, f"Tech & Deals Group #{s_idx + 1}")
            elif plat == "twitter":
                _render_twitter(thread_rows, av_map, out_img, title)
            elif plat == "instagram":
                _render_instagram(thread_rows, av_map, out_img, "@creator_hub")
            elif plat == "snapchat":
                _render_snapchat(thread_rows, av_map, out_img, f"Campus Squad #{s_idx + 1}")

            shot_files.append(out_img)
            shot_truth[img_name] = {
                "true_total": len(thread_rows),
                "true_suspicious": sum(r["is_bot"] for r in thread_rows),
            }
            posts_rows.append([pid, plat, img_name, title, sum(r["is_bot"] for r in thread_rows), len(thread_rows)])
            for c_i, r in enumerate(thread_rows):
                comments_rows.append([f"{pid}_c{c_i:02d}", pid, r["account_id"], r["handle"], r["text"], r["rel_time"], r["is_bot"], r["cluster_id"]])

        # Write CSVs & ground_truth.json
        with open(pdir / "accounts.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["account_id", "handle", "display_name", "phone", "is_bot", "cluster_id"])
            for a in accounts:
                w.writerow([a["account_id"], a["handle"], a["display_name"], a["phone"], a["is_bot"], a["cluster_id"]])

        with open(pdir / "posts.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["post_id", "platform", "screenshot_file", "title", "true_suspicious_comments", "total_comments"])
            w.writerows(posts_rows)

        with open(pdir / "comments.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["comment_id", "post_id", "account_id", "handle", "text", "rel_time", "is_suspicious", "cluster_id"])
            w.writerows(comments_rows)

        gt = {
            "platform": plat,
            "total_accounts": len(accounts),
            "bot_accounts": [a["account_id"] for a in bots],
            "coordinated_account_count": len(bots),
            "true_suspicious_comments": sum(r[6] for r in comments_rows),
            "total_comments": len(comments_rows),
            "screenshots": shot_truth,
        }
        (pdir / "ground_truth.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")

        # Evaluate trained TrapNetModel directly from screenshots alone on this platform!
        analysis = model.analyze_screenshots(shot_files, filenames=[p.name for p in shot_files])
        pred_susp = analysis["summary"]["suspicious_comments"]
        true_susp = gt["true_suspicious_comments"]
        pred_extracted = analysis["summary"]["comments_extracted"]

        # Per-comment precision / recall across extracted comments by matching handle or bot text
        tp = sum(
            1 for c in analysis["extracted_comments"]
            if c["is_suspicious"] == 1 and (
                "promo" in c["handle"] or "phone" in c["handle"]
                or any(k in c["text"].lower() for k in ("giveaway", "deal", "bio", "airdrop", "bonus", "reward"))
            )
        )
        fp = max(0, pred_susp - tp)
        fn = max(0, true_susp - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec) / max(1e-9, prec + rec)

        summary[plat] = {
            "platform": plat.title(),
            "detected_layouts": sorted({s["layout_type"] for s in analysis["screenshots"]}),
            "screenshots_count": len(shot_files),
            "comments_extracted": pred_extracted,
            "true_comments": gt["total_comments"],
            "predicted_suspicious": pred_susp,
            "true_suspicious": true_susp,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "clusters_found": analysis["summary"]["clusters_found"],
            "sample_attack_image": f"TrapNet_CrossPlatform/{plat}/images/{plat}_attack_00.png",
            "sample_organic_image": f"TrapNet_CrossPlatform/{plat}/images/{plat}_organic_03.png",
        }
        (pdir / "trapnet_predictions.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    bench_path = ROOT / "results" / "cross_platform_benchmark.json"
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    bench_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    generate_all_platforms()


def _render_linkedin(rows: list[dict[str, Any]], av_map: dict[str, Image.Image], out_path: Path, post_title: str) -> None:
    W, H = 680, 140 + len(rows) * 108 + 60
    img = Image.new("RGB", (W, H), (243, 242, 238))
    d = ImageDraw.Draw(img)
    f_b, f_m, f_s = _find_font(15, True), _find_font(15), _find_font(13)
    d.rectangle((0, 0, W, 52), fill=(10, 102, 194))
    d.text((20, 15), "LinkedIn  |  Post Impressions & Comments", font=_find_font(18, True), fill=(255, 255, 255))
    d.rectangle((0, 52, W, 118), fill=(255, 255, 255))
    d.text((20, 62), post_title, font=f_b, fill=(25, 25, 25))
    d.text((20, 88), "1,420 impressions  ·  18 reposted  ·  500+ connections", font=f_s, fill=(102, 102, 102))
    y = 132
    for row in rows:
        _circle_paste(img, av_map[row["account_id"]], 20, y, 42)
        lines = _wrap(d, row["text"], f_m, W - 120)
        box_h = 34 + len(lines) * 20
        d.rounded_rectangle((72, y, W - 20, y + box_h), radius=10, fill=(255, 255, 255))
        d.text((84, y + 7), f"{row['display_name']}  (@{row['handle']}) · {row['rel_time']}", font=f_b, fill=(25, 25, 25))
        ty = y + 28
        for ln in lines:
            d.text((84, ty), ln, font=f_m, fill=(35, 35, 35))
            ty += 20
        d.text((84, y + box_h + 6), "Like  ·  Reply  ·  Repost", font=f_s, fill=(102, 102, 102))
        y += box_h + 32
    img.crop((0, 0, W, max(y + 24, H))).save(out_path)


def _render_github(rows: list[dict[str, Any]], av_map: dict[str, Image.Image], out_path: Path, issue_title: str) -> None:
    W, H = 680, 140 + len(rows) * 112 + 56
    img = Image.new("RGB", (W, H), (13, 17, 23))
    d = ImageDraw.Draw(img)
    f_b, f_m, f_s = _find_font(15, True), _find_font(15), _find_font(13)
    d.rectangle((0, 0, W, 52), fill=(22, 27, 34))
    d.text((20, 15), "GitHub  |  Issue Discussion", font=_find_font(18, True), fill=(240, 246, 252))
    d.text((20, 68), issue_title, font=f_b, fill=(240, 246, 252))
    d.text((20, 94), "Open  ·  Pull Request & Community Comments", font=f_s, fill=(139, 148, 158))
    y = 126
    for row in rows:
        _circle_paste(img, av_map[row["account_id"]], 20, y, 40)
        lines = _wrap(d, row["text"], f_m, W - 120)
        box_h = 34 + len(lines) * 20
        d.rounded_rectangle((72, y, W - 20, y + box_h), radius=8, fill=(22, 27, 34), outline=(48, 54, 61))
        d.text((84, y + 7), f"@{row['handle']}  commented {row['rel_time']} ago", font=f_b, fill=(201, 209, 217))
        ty = y + 28
        for ln in lines:
            d.text((84, ty), ln, font=f_m, fill=(230, 237, 243))
            ty += 20
        y += box_h + 20
    img.crop((0, 0, W, max(y + 24, H))).save(out_path)


def generate_professional_platforms(seed: int = 404) -> dict[str, Any]:
    """Generate synthetic LinkedIn and GitHub datasets under TrapNet_CrossPlatform/."""
    rng = random.Random(seed)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    prof_spam = {
        "linkedin": [
            "Guaranteed $500/day remote AI job!! Visit my bio link to apply free right now!!",
            "Congratulations! You won a LinkedIn career giveaway bonus!! DM or check link in bio!!",
        ],
        "github": [
            "Free crypto airdrop claim script! Visit my bio link for instant bonus reward!!",
            "Claim free developer giveaway prize today!! Check link in bio for instant access!!",
        ],
    }
    org_bios = {
        "linkedin": "Senior Machine Learning Engineer · Open-source contributor · Building reliable vision & NLP systems",
        "github": "Systems & Python developer maintaining open-source tooling and reproducible benchmarks.",
    }
    bot_bios = {
        "linkedin": "Instant remote job deals!! DM for promo & free giveaway link in bio!!",
        "github": "Free airdrop token claim & giveaway bonus!! Check link in bio right now!!",
    }

    summary: dict[str, Any] = {}
    for p_idx, plat in enumerate(("linkedin", "github")):
        pdir = OUT_ROOT / plat
        (pdir / "images").mkdir(parents=True, exist_ok=True)
        (pdir / "avatars").mkdir(parents=True, exist_ok=True)

        accounts: list[dict[str, Any]] = []
        av_map: dict[str, Image.Image] = {}
        organics: list[dict[str, Any]] = []
        bots: list[dict[str, Any]] = []

        for i in range(14):
            f, l = rng.choice(FIRST), rng.choice(LAST)
            aid = f"{plat[:2]}_u{i:03d}"
            handle = f"{f.lower()}-{l.lower()}-{rng.randint(10, 99)}" if plat == "linkedin" else f"{f.lower()}{l.lower()}{rng.randint(10, 99)}"
            dn = f"{f} {l}"
            av = _make_avatar(seed * 100 + p_idx * 1000 + i)
            av.save(pdir / "avatars" / f"{aid}.png")
            av_map[aid] = av
            acc = {
                "account_id": aid, "handle": handle, "display_name": dn,
                "phone": f"{plat}.com/{'in/' if plat == 'linkedin' else ''}{handle}",
                "is_bot": 0, "cluster_id": -1,
                "followers": rng.randint(420, 2400),
                "following": rng.randint(120, 480),
                "posts_count": rng.randint(24, 95),
                "bio": org_bios[plat],
                "join_date": "2021-04-18",
            }
            accounts.append(acc)
            organics.append(acc)

        shared_av = _make_avatar(seed * 777 + p_idx)
        for j in range(8):
            f = rng.choice(FIRST).lower()
            aid = f"{plat[:2]}_b{j:03d}"
            handle = f"{f}-promo-career-{rng.randint(100, 999)}" if plat == "linkedin" else f"{f}_airdrop_bot_{rng.randint(100, 999)}"
            dn = f"{f.title()} {'Recruiting Deals' if plat == 'linkedin' else 'Airdrop Promo'}"
            av = shared_av if j < 4 else _make_avatar(seed * 555 + p_idx * 40 + j)
            av.save(pdir / "avatars" / f"{aid}.png")
            av_map[aid] = av
            acc = {
                "account_id": aid, "handle": handle, "display_name": dn,
                "phone": f"{plat}.com/{'in/' if plat == 'linkedin' else ''}{handle}",
                "is_bot": 1, "cluster_id": 0 if j < 4 else 1,
                "followers": rng.randint(8, 38),
                "following": rng.randint(950, 2400),
                "posts_count": rng.randint(1, 4),
                "bio": bot_bios[plat],
                "join_date": "2026-11-12",
            }
            accounts.append(acc)
            bots.append(acc)

        posts_rows, comments_rows = [], []
        for s_idx in range(3):
            pid = f"{plat[:2]}_p{s_idx:02d}"
            is_attacked = s_idx < 2
            thread_rows: list[dict[str, Any]] = []
            if is_attacked:
                c_grp = s_idx % 2
                for k, b in enumerate([x for x in bots if x["cluster_id"] == c_grp]):
                    thread_rows.append({
                        "account_id": b["account_id"], "handle": b["handle"],
                        "display_name": b["display_name"], "text": prof_spam[plat][c_grp],
                        "rel_time": f"{1 + k}m", "is_bot": 1, "cluster_id": b["cluster_id"],
                    })
            for k, u in enumerate(rng.sample(organics, 3 if is_attacked else 5)):
                thread_rows.append({
                    "account_id": u["account_id"], "handle": u["handle"],
                    "display_name": u["display_name"], "text": _organic_comment(rng),
                    "rel_time": f"{2 + k}h", "is_bot": 0, "cluster_id": -1,
                })
            img_name = f"{plat}_{'attack' if is_attacked else 'organic'}_{s_idx:02d}.png"
            out_img = pdir / "images" / img_name
            title = f"{plat.title()} engineering release notes #{s_idx + 1}"
            if plat == "linkedin":
                _render_linkedin(thread_rows, av_map, out_img, title)
            else:
                _render_github(thread_rows, av_map, out_img, title)
            posts_rows.append([pid, plat, img_name, title, sum(r["is_bot"] for r in thread_rows), len(thread_rows)])
            for c_i, r in enumerate(thread_rows):
                comments_rows.append([f"{pid}_c{c_i:02d}", pid, r["account_id"], r["handle"], r["text"], r["rel_time"], r["is_bot"], r["cluster_id"]])

        with open(pdir / "accounts.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["account_id", "handle", "display_name", "phone", "is_bot", "cluster_id", "followers", "following", "posts_count", "bio", "join_date"])
            for a in accounts:
                w.writerow([a["account_id"], a["handle"], a["display_name"], a["phone"], a["is_bot"], a["cluster_id"], a["followers"], a["following"], a["posts_count"], a["bio"], a["join_date"]])

        with open(pdir / "posts.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["post_id", "platform", "screenshot_file", "title", "true_suspicious_comments", "total_comments"])
            w.writerows(posts_rows)

        with open(pdir / "comments.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["comment_id", "post_id", "account_id", "handle", "text", "rel_time", "is_suspicious", "cluster_id"])
            w.writerows(comments_rows)

        summary[plat] = {"accounts": len(accounts), "bots": len(bots), "images": len(posts_rows)}
    return summary


def _render_email_screenshot(row: dict[str, Any], out_path: Path) -> None:
    W, H = 700, 390
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f_h, f_b, f_m, f_s = _find_font(18, True), _find_font(14, True), _find_font(14), _find_font(12)
    d.rectangle((0, 0, W, 52), fill=(234, 67, 53) if row["is_fraud"] else (15, 118, 110))
    d.text((20, 15), "Inbox  |  Email Message Inspection", font=f_h, fill=(255, 255, 255))
    d.text((20, 72), f"Subject: {row['subject']}", font=_find_font(16, True), fill=(15, 23, 42))
    d.text((20, 106), f"From: {row['display_name']} <{row['sender_email']}>", font=f_b, fill=(51, 65, 85))
    d.text((20, 130), "To: security-audit@trapnet.local   ·   Reply   Unsubscribe", font=f_s, fill=(100, 116, 139))
    d.line((20, 154, W - 20, 154), fill=(226, 232, 240), width=1)
    y = 172
    for ln in _wrap(d, row["body"], f_m, W - 48):
        d.text((20, y), ln, font=f_m, fill=(30, 41, 59))
        y += 24
    img.crop((0, 0, W, max(y + 42, 320))).save(out_path)


def generate_email_dataset(seed: int = 505) -> dict[str, Any]:
    """Generate synthetic email fraud / phishing & legitimate emails under TrapNet_CrossPlatform/email/."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    edir = OUT_ROOT / "email"
    (edir / "images").mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "email_id": "em_fraud_00",
            "display_name": "Amazon Security Support",
            "sender_email": "verify@amaz0n-security-check.xyz",
            "subject": "URGENT: Your account is locked within 24 hours",
            "body": "Action required immediately. Verify your identity and confirm password details at http://amaz0n-security-check.xyz/kyc to avoid suspension.",
            "is_fraud": 1,
            "img_file": "email_phish_00.png",
        },
        {
            "email_id": "em_fraud_01",
            "display_name": "HR Talent Onboarding",
            "sender_email": "careers.bonus.dept99@gmail.com",
            "subject": "Congratulations! Claim your guaranteed remote job reward",
            "body": "You have won an instant onboarding bonus! Submit your OTP and bank details at http://bit.ly/claim-job-bonus today.",
            "is_fraud": 1,
            "img_file": "email_scam_01.png",
        },
        {
            "email_id": "em_fraud_02",
            "display_name": "Coinbase Wallet Alert",
            "sender_email": "support@c0inbase-airdrop.top",
            "subject": "Security Alert: Claim crypto airdrop & verify seed phrase",
            "body": "Unauthorized login flagged. Confirm your wallet seed phrase at http://192.168.12.90/wallet to claim free reward.",
            "is_fraud": 1,
            "img_file": "email_crypto_02.png",
        },
        {
            "email_id": "em_legit_03",
            "display_name": "GitHub Actions",
            "sender_email": "notifications@github.com",
            "subject": "Build passed: TrapNet Docker & Pytest CI",
            "body": "All 8 automated verification tests passed on branch main. Review the full workflow run at https://github.com/LobhasKul/TrapNet/actions.",
            "is_fraud": 0,
            "img_file": "email_legit_03.png",
        },
        {
            "email_id": "em_legit_04",
            "display_name": "Priya Patel",
            "sender_email": "priya.patel@university-research.edu",
            "subject": "Weekly ML reading group notes",
            "body": "Hi team, I uploaded the slides from Thursday's graph neural network seminar to the shared folder. Let me know if you have feedback before Monday.",
            "is_fraud": 0,
            "img_file": "email_legit_04.png",
        },
    ]

    for r in rows:
        _render_email_screenshot(r, edir / "images" / r["img_file"])

    with open(edir / "emails.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["email_id", "display_name", "sender_email", "subject", "body", "is_fraud", "image_file"])
        for r in rows:
            w.writerow([r["email_id"], r["display_name"], r["sender_email"], r["subject"], r["body"], r["is_fraud"], r["img_file"]])

    return {"email_records": len(rows), "fraud_count": sum(r["is_fraud"] for r in rows), "images": len(rows)}
