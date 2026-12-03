"""Automated test suite for TrapNet multimodal detection, cross-platform OCR, SQLite cases, and FastAPI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from app import app
from trapnet.data_loader import load_dataset
from trapnet.nlp_engine import handle_similarity, normalize_homoglyphs
from trapnet.pipeline import TrapNetModel
from trapnet.vision_ocr import parse_screenshot

ROOT = Path(__file__).resolve().parent.parent


def _font(sz: int = 16):
    for fp in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(fp).exists():
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()


def _make_mock_platform_image(path: Path, bg: tuple[int, int, int], fg: tuple[int, int, int], header: str, rows: list[list[str]], footer: str):
    img = Image.new("RGB", (620, 760), bg)
    d = ImageDraw.Draw(img)
    f_hdr = _font(18)
    f_txt = _font(15)
    d.text((24, 22), header, font=f_hdr, fill=fg)
    y = 75
    for idx, lines in enumerate(rows):
        d.ellipse((20, y, 56, y + 36), fill=(60 + (idx * 35) % 160, 130, 210))
        for ln in lines:
            d.text((70, y), ln, font=f_txt, fill=fg)
            y += 22
        y += 26
    d.text((24, 710), footer, font=f_txt, fill=(140, 150, 160))
    img.save(path)


def test_dataset_schema_and_ground_truth():
    ds = load_dataset(ROOT / "TrapNet_Dataset")
    assert len(ds.accounts) == 306
    assert len(ds.comments) == 746
    assert ds.ground_truth["coordinated_account_count"] == 60
    assert len(ds.ground_truth["impersonators"]) == 6


def test_homoglyph_impersonation_similarity():
    assert normalize_homoglyphs("s4na_gupta") == "sana_gupta"
    assert normalize_homoglyphs("real_aarav.green") == "aarav.green"
    assert handle_similarity("hug017", "hugo17") > 0.80
    assert handle_similarity("ravi_youngg", "ravi_young") > 0.90


def test_ocr_profile_and_instagram_extraction():
    prof = parse_screenshot(ROOT / "TrapNet_Dataset/images/profile_u0001_v0.jpg")
    assert prof.layout_type == "profile"
    assert prof.profile_handle == "@zoenair"
    assert prof.counts["followers"] == 1599

    ig_notif = parse_screenshot(ROOT / "sample_screenshots/instagram_notifications_1.jpg")
    assert ig_notif.layout_type == "notifications_feed"
    assert len(ig_notif.comments) == 7
    assert ig_notif.post_author_handle == "@des_teamgemini"

    ig_comments = parse_screenshot(ROOT / "sample_screenshots/instagram_comments_1.jpg")
    assert ig_comments.layout_type == "instagram_comments"
    assert ig_comments.post_author_handle == "@jayjogane.official"
    assert len(ig_comments.comments) >= 8


def test_universal_cross_platform_social_parsing(tmp_path: Path):
    # 1) X / Twitter thread with coordinated spam replies
    tw_path = tmp_path / "twitter_thread.png"
    _make_mock_platform_image(
        tw_path, (15, 20, 25), (240, 244, 248),
        "Post   120 Reposts   540 Likes   18K Views",
        [
            ["AlexBot1 @alex_k1101 · 1m", "Visit my bio for free crypto giveaway!!"],
            ["MiaBot2 @mia_r4420 · 1m", "Visit my bio for free crypto giveaway!!"],
            ["SamUser @sam_organic · 3h", "Interesting analysis on the chart."],
        ],
        "Post your reply",
    )
    tw_parsed = parse_screenshot(tw_path)
    assert tw_parsed.layout_type == "twitter_x"
    assert len(tw_parsed.comments) >= 3
    assert any("alex_k1101" in c.handle for c in tw_parsed.comments)

    # 2) TikTok comments
    tt_path = tmp_path / "tiktok_comments.png"
    _make_mock_platform_image(
        tt_path, (255, 255, 255), (20, 20, 20),
        "342 comments",
        [
            ["deals_promo_11", "Check our page for daily deals!!", "2m   Reply"],
            ["deals_promo_22", "Check our page for daily deals!!", "2m   Reply"],
        ],
        "Add comment...",
    )
    tt_parsed = parse_screenshot(tt_path)
    assert tt_parsed.layout_type == "tiktok"
    assert len(tt_parsed.comments) >= 2

    # 3) Facebook thread
    fb_path = tmp_path / "facebook_comments.png"
    _make_mock_platform_image(
        fb_path, (255, 255, 255), (25, 25, 25),
        "Most relevant",
        [
            ["Rohan Promo", "Amazing content! Visit my page for giveaways!", "1m · Like · Reply"],
            ["Kiran Deals", "Amazing content! Visit my page for giveaways!", "2m · Like · Reply"],
        ],
        "Write a comment...",
    )
    fb_parsed = parse_screenshot(fb_path)
    assert fb_parsed.layout_type == "facebook"
    assert len(fb_parsed.comments) >= 2

    # 4) WhatsApp group chat burst
    wa_path = tmp_path / "whatsapp_chat.png"
    _make_mock_platform_image(
        wa_path, (238, 232, 222), (25, 25, 25),
        "Community Group - WhatsApp",
        [
            ["+91 98110 22334", "Join link in bio for guaranteed daily giveaway", "10:21 AM"],
            ["+91 98110 55667", "Join link in bio for guaranteed daily giveaway", "10:21 AM"],
        ],
        "Type a message",
    )
    wa_parsed = parse_screenshot(wa_path)
    assert wa_parsed.layout_type == "whatsapp_chat"
    assert len(wa_parsed.comments) >= 2

    # 5) Snapchat chat
    sc_path = tmp_path / "snapchat_chat.png"
    _make_mock_platform_image(
        sc_path, (255, 255, 255), (20, 20, 20),
        "Snapchat Group   Delivered",
        [
            ["@snap_bot1", "Free gift link on my profile!", "10:15 AM"],
            ["@snap_bot2", "Free gift link on my profile!", "10:15 AM"],
        ],
        "Send a chat",
    )
    sc_parsed = parse_screenshot(sc_path)
    assert sc_parsed.layout_type == "snapchat"
    assert len(sc_parsed.comments) >= 2

    # End-to-end multimodal analysis on Twitter + WhatsApp screenshots
    model = TrapNetModel.load(ROOT / "models")
    res = model.analyze_screenshots([tw_path, wa_path], ["twitter_thread.png", "whatsapp_chat.png"])
    assert res["summary"]["comments_extracted"] >= 5
    assert res["summary"]["suspicious_comments"] >= 4


def test_fastapi_and_case_store_endpoints():
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ov = client.get("/api/overview")
    assert r_ov.status_code == 200
    data = r_ov.json()
    assert data["report"]["coordinated_account_count"]["predicted"] == 60

    r_exp = client.get("/api/export-benchmark")
    assert r_exp.status_code == 200

    r_net = client.get("/api/network")
    assert r_net.status_code == 200
    assert len(r_net.json()["nodes"]) == 306

    sample_payload = {"summary": {"accounts_extracted": 3, "suspicious_comments": 2, "flagged_accounts": 2, "clusters_found": 1}, "screenshots": []}
    r_save = client.post("/api/cases", json={"title": "Test Case", "analysis": sample_payload})
    assert r_save.status_code == 200
    cid = r_save.json()["case_id"]
    assert any(c["case_id"] == cid for c in client.get("/api/cases").json()["cases"])
    assert client.get(f"/api/cases/{cid}").status_code == 200
    assert client.delete(f"/api/cases/{cid}").status_code == 200

    # Live investigation logging + feedback updates Overview and Accuracy dynamically
    r_live = client.get("/api/live-activity")
    assert r_live.status_code == 200
    r_acc = client.get("/api/accuracy-comparison")
    assert r_acc.status_code == 200
    assert "live_investigations" in r_acc.json()


def test_profile_link_analyzer_endpoint():
    client = TestClient(app)
    r_pre = client.get("/api/profile-presets")
    assert r_pre.status_code == 200
    assert len(r_pre.json()["presets"]) >= 4

    # 1) Organic TrapNet handle via Instagram URL
    r_org = client.post("/api/analyze-profile", data={"url": "https://instagram.com/zoenair"})
    assert r_org.status_code == 200
    d_org = r_org.json()
    assert d_org["verdict"]["safety"] == "SAFE"
    assert d_org["verdict"]["identity_type"] == "REAL PERSON"
    assert d_org["stats"]["followers"] == 1599

    # 2) External URL with user-provided spam stats & content
    r_bot = client.post(
        "/api/analyze-profile",
        data={
            "url": "https://x.com/giveaway_bot_9912",
            "followers": "25",
            "following": "1950",
            "posts_count": "3",
            "bio": "DM for promo | Free giveaways link in bio!!",
            "contents_text": "Amazing content! Visit my page for free giveaways, link in bio!!\nAmazing content! Visit my page for free giveaways, link in bio!!",
        },
    )
    assert r_bot.status_code == 200
    d_bot = r_bot.json()
    assert d_bot["verdict"]["safety"] == "UNSAFE"
    assert d_bot["verdict"]["quality"] == "BAD"
    assert d_bot["content_analysis"]["suspicious_count"] == 2

    # 3) LinkedIn & GitHub presets (both organic & bot)
    presets = r_pre.json()["presets"]
    li_preset = next((p for p in presets if "linkedin.com/in/" in p["url"] and "SAFE" in p["tag"]), None)
    li_bot = next((p for p in presets if "linkedin.com/in/" in p["url"] and "BOT" in p["tag"]), None)
    gh_bot = next((p for p in presets if "github.com/" in p["url"] and "BOT" in p["tag"]), None)
    assert li_preset is not None and li_bot is not None and gh_bot is not None

    d_li_org = client.post("/api/analyze-profile", data={"url": li_preset["url"]}).json()
    assert d_li_org["platform"] == "linkedin"
    assert d_li_org["verdict"]["safety"] == "SAFE"
    assert d_li_org["verdict"]["identity_type"] == "REAL PERSON"

    d_li_bot = client.post("/api/analyze-profile", data={"url": li_bot["url"]}).json()
    assert d_li_bot["platform"] == "linkedin"
    assert d_li_bot["verdict"]["safety"] == "UNSAFE"

    d_gh_bot = client.post("/api/analyze-profile", data={"url": gh_bot["url"]}).json()
    assert d_gh_bot["platform"] == "github"
    assert d_gh_bot["verdict"]["safety"] == "UNSAFE"


def test_universal_url_parsing_and_meta_decoding():
    from trapnet.profile_analyzer import _parse_html_meta_tags, _parse_social_url

    assert _parse_social_url("https://www.instagram.com/jayjogane.official/?hl=en")["handle"] == "jayjogane.official"
    assert _parse_social_url("https://www.threads.net/@zuck")["platform"] == "threads"
    assert _parse_social_url("https://bsky.app/profile/bsky.app")["platform"] == "bluesky"
    assert _parse_social_url("https://mastodon.social/@Gargron")["platform"] == "mastodon"
    assert _parse_social_url("https://www.youtube.com/@GoogleDevelopers")["platform"] == "youtube"
    assert _parse_social_url("https://www.linkedin.com/in/rohan-das-10/")["platform"] == "linkedin"

    sample_ig_html = '''
    <meta property="og:title" content="Jay Jogane (&#064;jayjogane.official) &#x2022; Instagram" />
    <meta property="og:description" content="740 Followers, 6,057 Following, 24 Posts - See Instagram" />
    <meta content="740 Followers, 6,057 Following, 24 Posts - Jay Jogane on Instagram: &quot;Line 1
    Line 2&quot;" name="description" />
    '''
    meta = _parse_html_meta_tags(sample_ig_html)
    assert meta["og:title"] == "Jay Jogane (@jayjogane.official) • Instagram"
    assert "Line 1" in meta["description"] and "Line 2" in meta["description"]


def test_email_fraud_analyzer_endpoint():
    client = TestClient(app)
    r_pre = client.get("/api/email-presets")
    assert r_pre.status_code == 200
    assert len(r_pre.json()["presets"]) >= 4

    # 1) Brand spoofing phishing email
    r_phish = client.post(
        "/api/analyze-email",
        data={
            "sender_email": "security-alert@paypa1-verify.xyz",
            "display_name": "PayPal Security",
            "subject": "URGENT: Your account is suspended within 24 hours",
            "body": "Action required immediately. Verify your identity at http://paypa1-verify.xyz/login",
        },
    )
    assert r_phish.status_code == 200
    d_ph = r_phish.json()
    assert d_ph["verdict"]["safety"] == "UNSAFE"
    assert d_ph["sender_audit"]["spoofed_brand"] == "paypal"
    assert d_ph["urls_audited"][0]["suspicious"] is True

    # 2) Legitimate notification email
    r_legit = client.post(
        "/api/analyze-email",
        data={
            "sender_email": "notifications@github.com",
            "display_name": "GitHub",
            "subject": "Weekly repository summary",
            "body": "All continuous integration checks passed cleanly on main at https://github.com/LobhasKul/TrapNet",
        },
    )
    assert r_legit.status_code == 200
    assert r_legit.json()["verdict"]["safety"] == "SAFE"

    # 3) Email screenshot OCR + raw SMTP header extraction
    em_shot = ROOT / "TrapNet_CrossPlatform" / "email" / "images" / "email_phish_00.png"
    assert em_shot.exists()
    sample_hdr = (
        "Return-Path: <bounce@paypa1-verify.xyz>\n"
        "Authentication-Results: mx.google.com; spf=fail smtp.mailfrom=paypa1-verify.xyz; dmarc=fail\n"
        "Received: from mail.paypa1-verify.xyz (198.51.100.42) by mx.example.com"
    )
    with open(em_shot, "rb") as f:
        r_ocr = client.post(
            "/api/analyze-email",
            data={"sender_email": "", "subject": "", "body": "", "raw_headers": sample_hdr},
            files=[("files", ("email_phish_00.png", f, "image/png"))],
        )
    assert r_ocr.status_code == 200
    d_ocr = r_ocr.json()
    assert d_ocr["verdict"]["safety"] == "UNSAFE"
    assert any(r["ip"] == "198.51.100.42" for r in d_ocr["header_network_audit"]["relay_ips"])
    assert d_ocr["header_network_audit"]["auth_results"]["spf"] == "fail"
    assert len(d_ocr["image_forensics"]["files"]) == 1
    assert d_ocr["image_forensics"]["files"][0]["dhash"]
    assert d_ocr["live_event_id"]
    r_fb = client.post(f"/api/live-activity/{d_ocr['live_event_id']}/feedback", json={"is_correct": True})
    assert r_fb.status_code == 200
    assert r_fb.json()["verified_feedback_count"] >= 1
    assert r_fb.json()["live_human_accuracy"] >= 0.5


def test_visual_qa_tasks_and_vlm_report():
    import json
    vt_path = ROOT / "results" / "visual_tasks.json"
    vlm_path = ROOT / "results" / "vlm_evaluation_report.json"
    assert vt_path.exists() and vlm_path.exists()
    tasks = json.loads(vt_path.read_text(encoding="utf-8"))
    rep = json.loads(vlm_path.read_text(encoding="utf-8"))
    assert len(tasks) == 20
    assert rep["total_visual_qa_tasks"] == 20
    assert rep["overall"]["gemini_accuracy"] >= rep["overall"]["trapnet_accuracy"]


def test_track2_ablation_and_mutation_artifacts():
    import json
    t2_path = ROOT / "results" / "track2_ablation_and_stress.json"
    assert t2_path.exists()
    t2 = json.loads(t2_path.read_text(encoding="utf-8"))
    assert t2["mutation_sanity_check"]["mutation_caught"] is True
    assert t2["modality_ablation"]["multimodal_fusion"]["f1"] >= t2["modality_ablation"]["vision_only"]["f1"]
    assert len(t2["visual_degradation_stress_test"]) == 3
