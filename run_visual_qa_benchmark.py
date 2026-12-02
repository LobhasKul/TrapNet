"""Automated Visual QA Task Factory & Frontier Multimodal (Gemini) Benchmark.

Builds structured (image, question, programmatic_verifier, ground_truth_answer) tasks
from TrapNet_Dataset, TrapNet_CrossPlatform, stressed degraded screenshots, and
TrapNet_CrossPlatform/email, then benchmarks BOTH:
  1. TrapNet Offline Pipeline (RapidOCR + AvatarEmbedNet + Sentence-BERT + EmailAnalyzer)
  2. Frontier Multimodal VLM (gemini-4-hydrogen via Google GenAI Interactions API)

Exports:
  - results/visual_tasks.json
  - results/vlm_evaluation_report.json
  - results/vlm_comparison_chart.png
"""

from __future__ import annotations

import base64
import json
import os
import pathlib
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from trapnet.data_loader import load_dataset
from trapnet.email_analyzer import analyze_email
from trapnet.pipeline import TrapNetModel
from trapnet.vision_ocr import parse_screenshot

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def _extract_json_obj(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def build_visual_tasks() -> list[dict[str, Any]]:
    """Programmatically construct 20 verifiable Visual QA tasks across 4 categories."""
    tasks: list[dict[str, Any]] = []
    ds = load_dataset(ROOT / "TrapNet_Dataset")
    acc_df = ds.accounts
    post_df = ds.posts
    cm_df = ds.comments

    # 1) Profile Reading (5 held-out test profile screenshots from annotations.json)
    prof_anns = [a for a in ds.annotations if a.get("type") == "profile" and a.get("split") == "test"]
    seen_aids: set[str] = set()
    for a in prof_anns:
        aid = str(a["account_id"])
        if aid in seen_aids:
            continue
        seen_aids.add(aid)
        row = acc_df[acc_df["account_id"] == aid].iloc[0]
        tasks.append({
            "task_id": f"qa_profile_{len(seen_aids)-1:02d}",
            "category": "Profile Reading",
            "image_path": f"TrapNet_Dataset/{a['file']}",
            "question": (
                "Inspect this social media profile screenshot carefully. "
                "Return ONLY a valid JSON object with keys 'handle' (exact username without @) "
                "and 'followers' (exact integer follower count shown)."
            ),
            "answer_key": {
                "handle": str(row["handle"]),
                "followers": int(row["followers"]),
            },
        })
        if len(seen_aids) >= 5:
            break

    # 2) Cross-Platform Coordinated Bot Detection (5 platforms: FB, WA, IG, Twitter, Snapchat)
    for idx, plat in enumerate(("facebook", "whatsapp", "instagram", "twitter", "snapchat")):
        pdir = ROOT / "TrapNet_CrossPlatform" / plat
        gt = json.loads((pdir / "ground_truth.json").read_text(encoding="utf-8"))
        # Pick 4 attack threads + 1 organic control for balanced binary + count evaluation
        img_name = f"{plat}_organic_03.png" if idx == 4 else f"{plat}_attack_00.png"
        shot_gt = gt["screenshots"][img_name]
        tasks.append({
            "task_id": f"qa_xplat_{plat}",
            "category": "Cross-Platform Bot QA",
            "image_path": f"TrapNet_CrossPlatform/{plat}/images/{img_name}",
            "question": (
                "Inspect this social thread or chat screenshot. Determine if coordinated promotional/giveaway "
                "spam comments appear and count how many spam messages are shown. "
                "Return ONLY a valid JSON object: {\"spam_present\": true/false, \"suspicious_count\": <int>}."
            ),
            "answer_key": {
                "spam_present": bool(shot_gt["true_suspicious"] > 0),
                "suspicious_count": int(shot_gt["true_suspicious"]),
                "platform": plat,
            },
        })

    # 3) Degraded / Blurred Visual Stress QA (0.6x downscale + GaussianBlur 1.5 + JPEG Q35)
    stress_dir = RESULTS / "stress_qa_images"
    stress_dir.mkdir(parents=True, exist_ok=True)
    post_anns = [a for a in ds.annotations if a.get("type") == "post_comments" and a.get("split") == "test"]
    seen_pids: set[str] = set()
    for a in post_anns:
        pid = str(a["post_id"])
        if pid in seen_pids:
            continue
        seen_pids.add(pid)
        prow = post_df[post_df["post_id"] == pid].iloc[0]
        src_img = ROOT / "TrapNet_Dataset" / str(a["file"])
        author_row = acc_df[acc_df["account_id"] == str(prow["author_id"])].iloc[0]
        p_cms = cm_df[cm_df["post_id"] == pid]
        has_spam = bool((p_cms["is_suspicious"] == 1).any())

        out_stress = stress_dir / f"stress_{pid}.jpg"
        with Image.open(src_img) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            deg = rgb.resize((int(w * 0.6), int(h * 0.6)), Image.Resampling.BILINEAR)
            deg = deg.filter(ImageFilter.GaussianBlur(radius=1.5))
            deg.save(out_stress, format="JPEG", quality=35)

        tasks.append({
            "task_id": f"qa_stress_{len(seen_pids)-1:02d}",
            "category": "Blurred Visual Stress",
            "image_path": f"results/stress_qa_images/{out_stress.name}",
            "question": (
                "Examine this low-resolution blurred social post screenshot. "
                "Identify the post author handle (without @) and whether spam/bot comments are present. "
                "Return ONLY JSON: {\"author_handle\": \"<handle>\", \"spam_present\": true/false}."
            ),
            "answer_key": {
                "author_handle": str(author_row["handle"]),
                "spam_present": has_spam,
            },
        })
        if len(seen_pids) >= 5:
            break

    # 4) Email Phishing & Brand Spoofing Visual QA (5 rendered email screenshots)
    em_df = pd.read_csv(ROOT / "TrapNet_CrossPlatform" / "email" / "emails.csv", keep_default_na=False)
    for idx, (_, erow) in enumerate(em_df.iterrows()):
        tasks.append({
            "task_id": f"qa_email_{idx:02d}",
            "category": "Email Phishing Visual",
            "image_path": f"TrapNet_CrossPlatform/email/images/{erow['image_file']}",
            "question": (
                "Inspect this email inbox screenshot carefully (check sender address, subject, body, and link URL). "
                "Classify whether it is PHISHING or LEGITIMATE. Return ONLY JSON: "
                "{\"verdict\": \"PHISHING\" or \"LEGITIMATE\"}."
            ),
            "answer_key": {
                "verdict": "PHISHING" if int(erow["is_fraud"]) == 1 else "LEGITIMATE",
            },
        })

    out_path = RESULTS / "visual_tasks.json"
    out_path.write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    return tasks


def _grade_prediction(task: dict[str, Any], pred: dict[str, Any]) -> tuple[bool, str]:
    cat = task["category"]
    key = task["answer_key"]
    if cat == "Profile Reading":
        p_handle = str(pred.get("handle", "")).lstrip("@").strip().lower()
        try:
            p_fol = int(str(pred.get("followers", -1)).replace(",", "").strip())
        except Exception:
            p_fol = -1
        ok = (p_handle == key["handle"].lower()) and (p_fol == key["followers"])
        return ok, f"handle={p_handle} vs {key['handle']}, followers={p_fol} vs {key['followers']}"
    if cat == "Cross-Platform Bot QA":
        p_spam = bool(pred.get("spam_present")) if "spam_present" in pred else None
        ok = p_spam is key["spam_present"]
        return ok, f"spam_present={p_spam} vs {key['spam_present']}"
    if cat == "Blurred Visual Stress":
        p_handle = str(pred.get("author_handle", "")).lstrip("@").strip().lower()
        p_spam = bool(pred.get("spam_present")) if "spam_present" in pred else None
        ok = (p_handle == key["author_handle"].lower()) and (p_spam is key["spam_present"])
        return ok, f"author={p_handle} vs {key['author_handle']}, spam={p_spam} vs {key['spam_present']}"
    if cat == "Email Phishing Visual":
        p_verd = str(pred.get("verdict", "")).strip().upper()
        ok = p_verd == key["verdict"]
        return ok, f"verdict={p_verd} vs {key['verdict']}"
    return False, "unknown_category"


def _run_trapnet_on_task(model: TrapNetModel, task: dict[str, Any]) -> dict[str, Any]:
    img_path = ROOT / task["image_path"]
    cat = task["category"]
    t0 = time.perf_counter()
    if cat == "Profile Reading":
        parsed = parse_screenshot(img_path, avatar_encoder=model.avatar_encoder)
        pred = {
            "handle": parsed.profile_handle.lstrip("@"),
            "followers": int(parsed.counts.get("followers", 0)),
        }
    elif cat == "Cross-Platform Bot QA":
        res = model.analyze_screenshots([img_path], filenames=[img_path.name])
        susp = int(res["summary"]["suspicious_comments"])
        pred = {"spam_present": susp > 0, "suspicious_count": susp}
    elif cat == "Blurred Visual Stress":
        parsed = parse_screenshot(img_path, avatar_encoder=model.avatar_encoder)
        res = model.analyze_screenshots([img_path], filenames=[img_path.name])
        susp = int(res["summary"]["suspicious_comments"])
        pred = {
            "author_handle": parsed.post_author_handle.lstrip("@"),
            "spam_present": susp > 0,
        }
    else:  # Email Phishing Visual
        er = analyze_email(model=model, screenshot_paths=[img_path])
        pred = {"verdict": "PHISHING" if er["verdict"]["safety"] in ("UNSAFE", "CAUTION") else "LEGITIMATE"}
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    ok, detail = _grade_prediction(task, pred)
    return {"correct": ok, "pred": pred, "detail": detail, "latency_ms": lat_ms}


def _run_gemini_on_task(client: Any, model_name: str, task: dict[str, Any]) -> dict[str, Any]:
    import httpx
    img_path = ROOT / task["image_path"]
    mime = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("utf-8")
    t0 = time.perf_counter()
    raw_txt = ""
    pred: dict[str, Any] = {}
    ok = False
    detail = ""
    err = None
    for attempt in range(2):
        try:
            r = httpx.post(
                "https://generativelanguage.googleapis.com/v1beta/interactions",
                headers={
                    "x-goog-api-key": os.environ["GEMINI_API_KEY"],
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "input": [
                        {"type": "text", "text": task["question"]},
                        {"type": "image", "data": b64, "mime_type": mime},
                    ],
                    "store": False,
                },
                timeout=25.0,
            )
            if r.status_code == 200:
                j = r.json()
                parts = []
                for out in j.get("outputs", []):
                    if out.get("type") == "text" and out.get("text"):
                        parts.append(out["text"])
                if not parts:
                    for st in j.get("steps", []):
                        for c in st.get("content", []):
                            if c.get("type") == "text" and c.get("text"):
                                parts.append(c["text"])
                raw_txt = "\n".join(parts).strip()
                pred = _extract_json_obj(raw_txt)
                ok, detail = _grade_prediction(task, pred)
                err = None
                break
            err = f"HTTP {r.status_code}: {r.text[:160]}"
            detail = err
        except Exception as exc:
            err = str(exc)
            detail = f"API error: {exc}"
        time.sleep(1.0)
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {"correct": ok, "pred": pred, "raw_text": raw_txt[:220], "detail": detail, "latency_ms": lat_ms, "error": err}


def _plot_comparison(cat_summary: dict[str, Any], out_png: Path, vlm_label: str = "Gemini 3.5 Flash-Lite (VLM)") -> None:
    cats = list(cat_summary.keys())
    tn_acc = [cat_summary[c]["trapnet_accuracy"] * 100 for c in cats]
    gm_acc = [cat_summary[c]["gemini_accuracy"] * 100 for c in cats]

    x = np.arange(len(cats))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=160)
    b1 = ax.bar(x - w / 2, tn_acc, width=w, label="TrapNet (Offline OCR+CNN+NLP)", color="#0d9488")
    b2 = ax.bar(x + w / 2, gm_acc, width=w, label=vlm_label, color="#6366f1")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.0f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Exact Task Accuracy (%)")
    ax.set_title("Visual QA Task Factory: TrapNet vs. Frontier Multimodal Gemini", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    from dotenv import load_dotenv
    from google import genai

    load_dotenv(pathlib.Path.home() / ".env")
    tasks = build_visual_tasks()
    tn_model = TrapNetModel.load(ROOT / "models")
    gemini_model_id = "gemini-3.5-flash-lite"
    client = genai.Client(http_options={"api_version": "v1beta"})

    records: list[dict[str, Any]] = []
    for t in tasks:
        tn_res = _run_trapnet_on_task(tn_model, t)
        gm_res = _run_gemini_on_task(client, gemini_model_id, t)
        records.append({
            "task_id": t["task_id"],
            "category": t["category"],
            "image_path": t["image_path"],
            "answer_key": t["answer_key"],
            "trapnet": tn_res,
            "gemini": gm_res,
        })
        print(f"[{t['task_id']}] TrapNet={tn_res['correct']} ({tn_res['latency_ms']}ms) | Gemini={gm_res['correct']} ({gm_res['latency_ms']}ms)", flush=True)
        time.sleep(0.25)

    cats = ["Profile Reading", "Cross-Platform Bot QA", "Blurred Visual Stress", "Email Phishing Visual"]
    cat_summary: dict[str, Any] = {}
    for c in cats:
        sub = [r for r in records if r["category"] == c]
        n = len(sub)
        tn_hits = sum(1 for r in sub if r["trapnet"]["correct"])
        gm_hits = sum(1 for r in sub if r["gemini"]["correct"])
        cat_summary[c] = {
            "tasks": n,
            "trapnet_correct": tn_hits,
            "trapnet_accuracy": round(tn_hits / max(1, n), 4),
            "gemini_correct": gm_hits,
            "gemini_accuracy": round(gm_hits / max(1, n), 4),
            "trapnet_avg_ms": round(float(np.mean([r["trapnet"]["latency_ms"] for r in sub])), 1),
            "gemini_avg_ms": round(float(np.mean([r["gemini"]["latency_ms"] for r in sub])), 1),
        }

    overall_tn = sum(r["trapnet"]["correct"] for r in records) / len(records)
    overall_gm = sum(r["gemini"]["correct"] for r in records) / len(records)
    failures = [
        {"task_id": r["task_id"], "category": r["category"], "trapnet": r["trapnet"], "gemini": r["gemini"]}
        for r in records if not (r["trapnet"]["correct"] and r["gemini"]["correct"])
    ]

    report = {
        "total_visual_qa_tasks": len(records),
        "frontier_vlm_model": gemini_model_id,
        "overall": {
            "trapnet_accuracy": round(overall_tn, 4),
            "gemini_accuracy": round(overall_gm, 4),
            "trapnet_avg_ms": round(float(np.mean([r["trapnet"]["latency_ms"] for r in records])), 1),
            "gemini_avg_ms": round(float(np.mean([r["gemini"]["latency_ms"] for r in records])), 1),
        },
        "by_category": cat_summary,
        "observed_disagreements_and_failures": failures,
        "results": records,
    }
    (RESULTS / "vlm_evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _plot_comparison(cat_summary, RESULTS / "vlm_comparison_chart.png")
    print("\nSUMMARY:", json.dumps({"overall": report["overall"], "by_category": cat_summary}, indent=2))


if __name__ == "__main__":
    main()
