"""TrapNet synthetic dataset generator.
Plants bot clusters, impersonators and bridge accounts, renders screenshots,
and writes ground-truth labels. Usage: python generate.py --scale 1 --variants 3 --seed 7
"""
import os, json, csv, random, argparse, glob
from datetime import datetime, timedelta
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

ap = argparse.ArgumentParser()
ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--variants", type=int, default=3)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default="TrapNet_Dataset")
A = ap.parse_args()
R = random.Random(A.seed); NR = np.random.RandomState(A.seed)
OUT = A.out
for d in ["images", "avatars"]: os.makedirs(f"{OUT}/{d}", exist_ok=True)
BASE = datetime(2026, 10, 1)
iso = lambda s: (BASE + timedelta(seconds=int(s))).strftime("%Y-%m-%d %H:%M:%S")

FIRST = "Emma Liam Olivia Noah Ava Ethan Mia Lucas Sofia Mason Isla Aarav Priya Rohan Ananya Kabir Diya Arjun Meera Vikram Zoe Leo Nora Omar Fatima Yusuf Chloe Hugo Lena Mateo Aisha Ravi Sana Tom Ella Dev Ira Jack Maya Kiran Ruby Sam Tara Uma Wes Yara Zane Nina Owen".split()
LAST = "Smith Patel Sharma Khan Brown Lee Garcia Rao Gupta Nair Singh Walker Young King Reddy Iyer Mehta Das Bose Clark Lopez Hall Allen Wright Scott Green Baker Adams Cook Bell Ward Fox Rose Hill Shah Jain Kapoor Verma Joshi".split()
BIOS = ["Coffee, code and long walks.", "Photographer. Traveller. Dreamer.", "Foodie | Runner | Dog person", "Building things on the internet.", "Cricket, chai and chill.", "Reader. Writer. Occasional chef.", "Tech enthusiast. Opinions my own.", "Student of life. Music is everything.", "Fitness and mindful living.", "Movie buff. Weekend hiker.", "Designer by day, gamer by night.", "Just here for the memes."]
TOPICS = {
 0: ("travel", ["the mountains", "that sunset", "the old town", "the beach trip", "the train ride"]),
 1: ("food", ["this recipe", "the street food", "that biryani", "the dessert", "the sourdough"]),
 2: ("tech", ["the new phone", "this update", "the open source tool", "that benchmark", "the laptop"]),
 3: ("fitness", ["the morning run", "this workout", "the marathon prep", "that yoga flow", "the gym routine"]),
}
POST_T = ["Finally got to try {x}. Worth every minute.", "Sharing a few thoughts on {x} today.", "Cannot stop thinking about {x}. Highly recommend.", "Weekend update: {x} did not disappoint.", "Honest review of {x} after one week."]
OPEN = ["Love this.", "Great post.", "Totally agree.", "Interesting take.", "Nice one.", "This is so true.", "Wow.", "Thanks for sharing.", "Been waiting for this."]
MID = ["I tried {x} last month and it was great.", "{x} is underrated honestly.", "How long did {x} take you?", "My friends keep talking about {x}.", "Not sure about {x} but I see your point.", "Would love more details on {x}.", "{x} changed my routine completely."]
END = ["", "", " Keep it up!", " Please post more.", " Following for more.", " Cheers!", " Any tips?"]
GENERIC = ["Great post!", "Nice!", "Love it", "So good", "Well said", "Thanks for sharing"]
B_L1 = "Amazing content! Visit my page for free giveaways, link in bio!!"
B_L2 = ["Follow for follow, check our page for daily deals!!", "Check our page for daily deals, follow for follow!", "Daily deals on our page, do follow for follow!!", "Visit our page for deals every day, follow back!", "Follow us back and grab the daily deals on our page!", "Our page has daily deals, follow for follow guys!"]
B_L3_PRE = ["so true", "love the vibe", "great pics", "needed this today", "wow nice", "this is cool"]
B_L3_BODY = ["btw we post free giveaways on our page", "our page does free giveaways every week", "check our page for free giveaways", "we give away free stuff on our profile", "free giveaways going on at our page"]
B_L4 = ["Totally agree, I have been using VeloPay for this and it is worth a look.", "Same experience here. VeloPay made it so much easier for me.", "Good point. A lot of people I know switched to VeloPay for exactly this.", "Honestly {x} is great, and VeloPay pairs really well with it.", "Tried this too. VeloPay was the missing piece for me."]
LEVEL = [1, 2, 3, 4]
WINDOW = {1: 120, 2: 600, 3: 3 * 3600, 4: 12 * 3600}

# ---------- avatars ----------
SKIN = [(255,220,185),(240,190,150),(210,160,120),(170,120,85),(120,80,55)]
HAIR = [(30,25,20),(80,50,30),(150,100,50),(200,170,90),(110,110,120),(160,40,40)]
def make_avatar(seed):
    r = random.Random(seed); S = 160
    c1 = np.array([r.randint(40,230) for _ in range(3)]); c2 = np.array([r.randint(40,230) for _ in range(3)])
    g = np.linspace(0, 1, S)[:, None, None]
    arr = (c1 * (1 - g) + c2 * g).astype(np.uint8); arr = np.repeat(arr, S, axis=1)
    img = Image.fromarray(arr); d = ImageDraw.Draw(img)
    shirt = tuple(r.randint(30,220) for _ in range(3)); skin = r.choice(SKIN); hair = r.choice(HAIR)
    d.ellipse((20,115,140,235), fill=shirt)
    d.rectangle((70,100,90,122), fill=skin)
    d.ellipse((48,35,112,115), fill=skin)
    st = r.randint(0, 3)
    if st == 0: d.pieslice((44,28,116,100), 180, 360, fill=hair)
    elif st == 1:
        d.ellipse((44,26,116,70), fill=hair); d.rectangle((44,48,56,98), fill=hair); d.rectangle((104,48,116,98), fill=hair)
    elif st == 3:
        d.pieslice((44,28,116,100), 180, 360, fill=hair); d.ellipse((68,12,92,36), fill=hair)
    ey = r.randint(68, 76)
    d.ellipse((66,ey,74,ey+8), fill=(30,30,30)); d.ellipse((86,ey,94,ey+8), fill=(30,30,30))
    d.arc((68,84,92,102), 20, 160, fill=(120,40,40), width=3)
    if r.random() < 0.3:
        d.ellipse((60,ey-4,78,ey+14), outline=(20,20,20), width=2); d.ellipse((82,ey-4,100,ey+14), outline=(20,20,20), width=2); d.line((78,ey+4,82,ey+4), fill=(20,20,20), width=2)
    return img
def edit_avatar(img, r):
    w, h = img.size; m = r.randint(4, 10)
    img = img.crop((m, m, w - m, h - m)).resize((w, h))
    img = ImageEnhance.Brightness(img).enhance(r.uniform(1.04, 1.15))
    a = np.array(img).astype(np.int16) + NR.randint(-6, 7, (h, w, 3)); return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

av_counter = [0]; avatar_files = {}
def new_avatar():
    gid = av_counter[0]; av_counter[0] += 1
    fn = f"avatars/a_{gid:04d}.png"; make_avatar(A.seed * 1000 + gid).save(f"{OUT}/{fn}"); avatar_files[gid] = fn; return gid

# ---------- accounts ----------
accounts = []; acc = {}
def add_acc(**kw):
    kw.setdefault("is_bot", 0); kw.setdefault("cluster_id", -1); kw.setdefault("community_id", -1)
    kw.setdefault("is_impersonator", 0); kw.setdefault("target_account", ""); kw.setdefault("is_bridge", 0)
    kw.setdefault("bridge_between", ""); kw.setdefault("avatar_edited", 0); kw.setdefault("verified_like", 0)
    accounts.append(kw); acc[kw["account_id"]] = kw; return kw

def human_handle():
    f, l = R.choice(FIRST), R.choice(LAST)
    return R.choice([f"{f}{l}", f"{f}_{l}", f"{f}.{l}", f"{f}{R.randint(1,99)}", f"{l}{f}"]).lower(), f"{f} {l}"

uid = [0]
def nid(prefix="u"):
    uid[0] += 1; return f"{prefix}{uid[0]:04d}"

N_H = int(240 * A.scale); K = 4
humans = []
for i in range(N_H):
    h, dn = human_handle(); gid = new_avatar()
    a = add_acc(account_id=nid(), handle=h, display_name=dn, bio=R.choice(BIOS), join_day=-R.randint(200, 1500),
                avatar_group=gid, community_id=i % K)
    humans.append(a)
comm = {k: [a for a in humans if a["community_id"] == k] for k in range(K)}

# bot clusters
sizes = [int(s * A.scale) for s in (14, 18, 12, 16)]
clusters = {}
for c in range(4):
    lvl = LEVEL[c]; members = []
    shared = [new_avatar() for _ in range(2 if lvl == 1 else 3)] if lvl <= 2 else None
    base_day = -R.randint(5, 25)
    for j in range(max(sizes[c], 4)):
        if lvl <= 2:
            f = R.choice(FIRST).lower(); h = f"{f}_{R.choice('kmstr')}{R.randint(1000,9999)}"; dn = f"{f.title()} {R.choice('KMSTR')}."; gid = R.choice(shared)
            bio = R.choice(["Follow for daily deals", "DM for promo", "Giveaways every day", ""]); jd = base_day - R.randint(0, 2)
        else:
            h, dn = human_handle(); gid = new_avatar(); bio = R.choice(BIOS); jd = base_day - R.randint(0, 120 if lvl == 3 else 400)
        members.append(add_acc(account_id=nid("b"), handle=h, display_name=dn, bio=bio, join_day=jd, avatar_group=gid, is_bot=1, cluster_id=c))
    clusters[c] = {"level": lvl, "members": members}

# impersonators
n_imp = max(3, int(6 * A.scale)); targets = R.sample(humans, n_imp); impersonators = []
def impersonate(handle):
    v = R.randint(0, 4)
    if v == 0: return handle.replace("o", "0", 1) if "o" in handle else handle + "_"
    if v == 1: return handle + "_official"
    if v == 2: return "real_" + handle
    if v == 3: return handle.replace("l", "1", 1) if "l" in handle else handle.replace("a", "4", 1)
    return handle[:-1] + handle[-1] * 2
for t in targets:
    gid = new_avatar(); gid_t = t["avatar_group"]
    imp = add_acc(account_id=nid("i"), handle=impersonate(t["handle"]), display_name=t["display_name"], bio=t["bio"], join_day=-R.randint(1, 15),
                  avatar_group=gid_t, avatar_edited=1, is_impersonator=1, target_account=t["account_id"])
    img = edit_avatar(Image.open(f"{OUT}/{avatar_files[gid_t]}").convert("RGB"), R); fn = f"avatars/a_{gid:04d}.png"; img.save(f"{OUT}/{fn}"); avatar_files[gid] = fn
    imp["avatar_file_id"] = gid; impersonators.append(imp)

# bridges
handler = clusters[0]["members"][0]; handler["is_bridge"] = 1; handler["bridge_between"] = "cluster_0|cluster_1"
cb = R.choice(comm[0] if len(comm[0]) > 3 else humans); cb["is_bridge"] = 1; cb["bridge_between"] = "community_0|community_2"

# ---------- edges ----------
edges = []
def E(s, d, t, ts=0, pl=0): edges.append((s, d, t, int(ts), pl))
fol = {a["account_id"]: set() for a in accounts}
def follow(s, d, pl=0, ts=0):
    if s != d and d not in fol[s]: fol[s].add(d); E(s, d, "follow", ts, pl)
for a in humans:
    for _ in range(np.random.poisson(10)):
        o = R.choice(comm[a["community_id"]]); follow(a["account_id"], o["account_id"])
    for _ in range(np.random.poisson(1.5)):
        follow(a["account_id"], R.choice(humans)["account_id"])
for c, info in clusters.items():
    m = info["members"]
    for x in m:
        for y in m:
            if x is not y and R.random() < 0.5: follow(x["account_id"], y["account_id"], 1)
        for _ in range(R.randint(6, 12)): follow(x["account_id"], R.choice(humans)["account_id"])
for x in clusters[1]["members"]:
    if R.random() < 0.45: follow(handler["account_id"], x["account_id"], 1); follow(x["account_id"], handler["account_id"], 1)
for k in (0, 2):
    for o in R.sample(comm[k], min(10, len(comm[k]))): follow(cb["account_id"], o["account_id"]); follow(o["account_id"], cb["account_id"])
for imp in impersonators:
    t = acc[imp["target_account"]]
    for f in [a for a in humans if t["account_id"] in fol[a["account_id"]]][:6]: follow(imp["account_id"], f["account_id"], 1)

# ---------- posts, comments, events ----------
def human_comment(k):
    if R.random() < 0.12: return R.choice(GENERIC)
    x = R.choice(TOPICS[k][1]); return (R.choice(OPEN) + " " + R.choice(MID).format(x=x) + R.choice(END)).strip()
def bot_comment(c, k):
    lvl = clusters[c]["level"]; x = R.choice(TOPICS[k][1])
    if lvl == 1: return B_L1
    if lvl == 2: return R.choice(B_L2)
    if lvl == 3:
        s = R.choice(B_L3_PRE) + " " + R.choice(B_L3_BODY)
        if R.random() < 0.3: s = s.replace("our", "ur")
        return s
    return R.choice(B_L4).format(x=x)

posts = []; comments = []; events = []; cid = [0]
N_P = int(36 * A.scale)
popular = sorted(humans, key=lambda a: -len(fol[a["account_id"]]))
campaign_map = {}
post_ids = list(range(N_P))
for c in range(4):
    for p in R.sample(post_ids, max(3, int(N_P * 0.17))): campaign_map.setdefault(p, []).append(c)
def ev(ts, acct, act, tgt, pl=0, camp=""): events.append((iso(ts), acct, act, tgt, pl, camp))
for p in range(N_P):
    au = R.choice(humans[:int(len(humans) * 0.5)]); k = au["community_id"]; t0 = R.randint(86400, 14 * 86400)
    pid = f"p{p:03d}"; x = R.choice(TOPICS[k][1])
    post = dict(post_id=pid, author_id=au["account_id"], text=R.choice(POST_T).format(x=x), ts=t0, topic=TOPICS[k][0], likes=0, shares=0, comments=0, campaign_clusters=campaign_map.get(p, []))
    pool = comm[k]
    for _ in range(R.randint(9, 16)):
        a = R.choice(pool if R.random() < 0.7 else humans)
        if a is au: continue
        ts = t0 + 30 + NR.exponential(3 * 3600); cid[0] += 1
        comments.append(dict(comment_id=f"c{cid[0]:05d}", post_id=pid, author_id=a["account_id"], text=human_comment(k), ts=ts, is_suspicious=0, cluster_id=-1, difficulty=0, paraphrase_of=""))
        ev(ts, a["account_id"], "comment", pid)
    for a in R.sample(humans, min(len(humans), R.randint(25, 90))):
        ts = t0 + NR.exponential(4 * 3600); post["likes"] += 1; ev(ts, a["account_id"], "like", pid)
        if R.random() < 0.1: post["shares"] += 1; ev(ts + 60, a["account_id"], "share", pid)
    for c in campaign_map.get(p, []):
        info = clusters[c]; win = WINDOW[info["level"]]; start = t0 + R.randint(120, 1800); first = None
        mem = R.sample(info["members"], max(3, int(len(info["members"]) * R.uniform(0.7, 1.0))))
        camp = f"camp_{c}_{pid}"
        for m in mem:
            ts = start + R.uniform(0, win); cid[0] += 1; cm = f"c{cid[0]:05d}"
            if first is None: first = cm
            comments.append(dict(comment_id=cm, post_id=pid, author_id=m["account_id"], text=bot_comment(c, k), ts=ts, is_suspicious=1, cluster_id=c, difficulty=info["level"], paraphrase_of="" if cm == first else first))
            ev(ts, m["account_id"], "comment", pid, 1, camp)
            lt = start + R.uniform(0, win); post["likes"] += 1; ev(lt, m["account_id"], "like", pid, 1, camp)
            if R.random() < 0.5: post["shares"] += 1; ev(lt + 30, m["account_id"], "share", pid, 1, camp)
            follow(m["account_id"], au["account_id"], 1, ts)
            ev(ts + 5, m["account_id"], "follow", au["account_id"], 1, camp)
    posts.append(post)
for cm in comments:
    next(p for p in posts if p["post_id"] == cm["post_id"])["comments"] += 1
for p in posts: E(p["author_id"], p["post_id"], "authored", p["ts"], 0)
for cm in comments: E(cm["author_id"], cm["post_id"], "reply", cm["ts"], cm["is_suspicious"])
events.sort()

# displayed counts
indeg = {a["account_id"]: 0 for a in accounts}
for s, d, t, ts, pl in edges:
    if t == "follow": indeg[d] += 1
for a in accounts:
    aid = a["account_id"]
    if a["is_bot"] and clusters[a["cluster_id"]]["level"] <= 2:
        a["followers"] = R.randint(15, 160); a["following"] = R.randint(500, 2200)
    elif a["is_bot"]:
        a["followers"] = max(10, indeg[aid] * R.randint(5, 20)); a["following"] = R.randint(150, 700)
    elif a["is_impersonator"]:
        a["followers"] = R.randint(30, 300); a["following"] = R.randint(100, 500)
    else:
        a["followers"] = max(5, indeg[aid] * R.randint(8, 40)); a["following"] = max(10, len(fol[aid]) * R.randint(3, 12))
    a["posts_count"] = R.randint(0, 40) if a["is_bot"] else R.randint(5, 600)
for t in targets: t["followers"] = max(t["followers"], R.randint(3000, 20000))

# ---------- rendering ----------
def find_font(bold):
    cands = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    ) + glob.glob("/usr/share/fonts/**/*.ttf", recursive=True)
    for p in cands:
        if os.path.exists(p):
            return p
    return None
FP, FB = find_font(False), find_font(True)
def F(sz, b=False):
    fp = FB if b else FP
    return ImageFont.truetype(fp, sz) if fp else ImageFont.load_default()
THEMES = {"light": dict(bg=(255,255,255), tx=(20,20,20), sub=(110,110,110), ln=(225,225,225), ac=(29,110,220)),
          "dark": dict(bg=(18,18,22), tx=(235,235,235), sub=(150,150,160), ln=(50,50,58), ac=(90,160,255)),
          "warm": dict(bg=(250,244,232), tx=(40,30,20), sub=(125,110,95), ln=(228,218,200), ac=(200,90,40))}
cache = {}
def avimg(gid, size, edited_id=None):
    key = (edited_id if edited_id is not None else gid, size)
    if key not in cache:
        fn = avatar_files[edited_id if edited_id is not None else gid]
        im = Image.open(f"{OUT}/{fn}").convert("RGB").resize((size, size)); m = Image.new("L", (size, size), 0); ImageDraw.Draw(m).ellipse((0, 0, size - 1, size - 1), fill=255); cache[key] = (im, m)
    return cache[key]
def av_of(a): return a.get("avatar_file_id")
def fmt(n): return f"{n/1000:.1f}K" if n >= 10000 else f"{n:,}"
def wrap(d, text, font, w):
    lines, cur = [], ""
    for wd in text.split():
        t = (cur + " " + wd).strip()
        if d.textlength(t, font=font) <= w: cur = t
        else: lines.append(cur); cur = wd
    lines.append(cur); return lines
def rel(sec):
    return f"{int(sec//60)}m" if sec < 3600 else (f"{int(sec//3600)}h" if sec < 86400 else f"{int(sec//86400)}d")

def render_post(post, cms, th, r):
    W = 720; T = THEMES[th]; img = Image.new("RGB", (W, 2400), T["bg"]); d = ImageDraw.Draw(img); els = []
    au = acc[post["author_id"]]; im, m = avimg(au["avatar_group"], 52, av_of(au)); img.paste(im, (20, 20), m)
    els.append(dict(kind="avatar", bbox=[20,20,72,72], account_id=au["account_id"]))
    d.text((84, 22), "@" + au["handle"], font=F(16, True), fill=T["tx"]); els.append(dict(kind="handle", bbox=[84,22,84+int(d.textlength("@"+au["handle"], font=F(16, True))),42], account_id=au["account_id"], text="@"+au["handle"]))
    d.text((84, 46), au["display_name"] + "  -  " + post["topic"], font=F(12), fill=T["sub"])
    y = 90
    for ln in wrap(d, post["text"], F(17), W - 40): d.text((20, y), ln, font=F(17), fill=T["tx"]); y += 24
    y += 8; cnt = f"Likes {fmt(post['likes'])}      Shares {fmt(post['shares'])}      Comments {post['comments']}"
    d.text((20, y), cnt, font=F(14, True), fill=T["ac"]); els.append(dict(kind="counts", bbox=[20,y,20+int(d.textlength(cnt, font=F(14, True))),y+18], text=cnt, likes=post["likes"], shares=post["shares"], comments=post["comments"])); y += 34
    d.line((0, y, W, y), fill=T["ln"], width=2); y += 14
    snap = max([c["ts"] for c in cms] + [post["ts"]]) + R.randint(600, 86400)
    for c in cms:
        a = acc[c["author_id"]]; im, m = avimg(a["avatar_group"], 40, av_of(a)); img.paste(im, (20, y), m)
        d.text((72, y), "@" + a["handle"], font=F(14, True), fill=T["tx"]); hw = int(d.textlength("@" + a["handle"], font=F(14, True)))
        tl = rel(snap - c["ts"]); d.text((W - 20 - d.textlength(tl, font=F(12)), y + 2), tl, font=F(12), fill=T["sub"])
        lines = wrap(d, c["text"], F(15), W - 92); ty = y + 22
        for ln in lines: d.text((72, ty), ln, font=F(15), fill=T["tx"]); ty += 20
        els.append(dict(kind="comment", comment_id=c["comment_id"], account_id=a["account_id"], text=c["text"], is_suspicious=c["is_suspicious"], cluster_id=c["cluster_id"],
                        avatar_bbox=[20,y,60,y+40], handle_bbox=[72,y,72+hw,y+18], text_bbox=[72,y+22,W-20,ty]))
        y = max(y + 44, ty) + 14
    return img.crop((0, 0, W, y + 6)), els

def render_profile(a, th):
    W, H = 640, 250; T = THEMES[th]; img = Image.new("RGB", (W, H), T["bg"]); d = ImageDraw.Draw(img); els = []
    im, m = avimg(a["avatar_group"], 120, av_of(a)); img.paste(im, (24, 24), m); els.append(dict(kind="avatar", bbox=[24,24,144,144], account_id=a["account_id"]))
    d.text((170, 28), a["display_name"], font=F(22, True), fill=T["tx"]); els.append(dict(kind="display_name", bbox=[170,28,170+int(d.textlength(a["display_name"], font=F(22, True))),56], text=a["display_name"]))
    hh = "@" + a["handle"]; d.text((170, 62), hh, font=F(16), fill=T["sub"]); els.append(dict(kind="handle", bbox=[170,62,170+int(d.textlength(hh, font=F(16))),82], text=hh, account_id=a["account_id"]))
    y = 94
    for ln in wrap(d, a["bio"] or "", F(15), W - 190)[:3]: d.text((170, y), ln, font=F(15), fill=T["tx"]); y += 21
    x = 24
    for lab, val in (("Posts", a["posts_count"]), ("Followers", a["followers"]), ("Following", a["following"])):
        s = fmt(val); d.text((x, 180), s, font=F(20, True), fill=T["tx"]); d.text((x, 208), lab, font=F(13), fill=T["sub"])
        els.append(dict(kind="count_" + lab.lower(), bbox=[x,180,x+int(d.textlength(s, font=F(20, True))),204], value=val)); x += 190
    return img, els

def augment(img, els, r):
    s = r.choice([1.0, 1.0, 0.9, 0.8, 0.75]); log = {"scale": s}
    if s != 1.0:
        img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
        def sc(b): return [int(v * s) for v in b]
        for e in els:
            for k in ("bbox", "avatar_bbox", "handle_bbox", "text_bbox"):
                if k in e: e[k] = sc(e[k])
    img = ImageEnhance.Brightness(img).enhance(r.uniform(0.88, 1.12)); img = ImageEnhance.Contrast(img).enhance(r.uniform(0.9, 1.1))
    if r.random() < 0.4: rad = r.uniform(0.5, 1.2); img = img.filter(ImageFilter.GaussianBlur(rad)); log["blur"] = round(rad, 2)
    if r.random() < 0.5:
        sg = r.uniform(3, 9); arr = np.array(img).astype(np.float32) + NR.normal(0, sg, (img.height, img.width, 3)); img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)); log["noise_sigma"] = round(sg, 1)
    jq = r.randint(35, 85) if r.random() < 0.5 else None; log["jpeg_quality"] = jq
    return img, log

def split_of(key): return ["train"] * 7 + ["val"] * 1 + ["test"] * 2 if False else ("train" if hash_str(key) % 10 < 7 else "val" if hash_str(key) % 10 < 8 else "test")
def hash_str(s): return sum((i + 1) * ord(c) for i, c in enumerate(s))

ann = []
by_post = {}
for c in comments: by_post.setdefault(c["post_id"], []).append(c)
for p in posts:
    cs = sorted(by_post.get(p["post_id"], []), key=lambda c: c["ts"])
    for v in range(A.variants):
        sub = cs if v == 0 else R.sample(cs, max(3, int(len(cs) * R.uniform(0.35, 0.7))))
        if v: sub = sorted(sub, key=lambda c: c["ts"])
        sub = sorted(R.sample(sub, min(14, len(sub))), key=lambda c: c["ts"]); th = R.choice(list(THEMES)); img, els = render_post(p, sub, th, R); img, log = augment(img, els, R)
        ext = "jpg" if log["jpeg_quality"] else "png"; fn = f"images/post_{p['post_id']}_v{v}.{ext}"
        img.save(f"{OUT}/{fn}", quality=log["jpeg_quality"] or 95) if ext == "jpg" else img.save(f"{OUT}/{fn}")
        ann.append(dict(file=fn, type="post_comments", post_id=p["post_id"], theme=th, size=[img.width, img.height], augment=log, split=split_of(p["post_id"]), elements=els))
for a in accounts:
    for v in range(max(1, A.variants - 1) if (a["is_bot"] or a["is_impersonator"] or a["is_bridge"] or a["account_id"] in {t["account_id"] for t in targets}) else 1):
        th = R.choice(list(THEMES)); img, els = render_profile(a, th); img, log = augment(img, els, R)
        ext = "jpg" if log["jpeg_quality"] else "png"; fn = f"images/profile_{a['account_id']}_v{v}.{ext}"
        img.save(f"{OUT}/{fn}", quality=log["jpeg_quality"] or 95) if ext == "jpg" else img.save(f"{OUT}/{fn}")
        ann.append(dict(file=fn, type="profile", account_id=a["account_id"], theme=th, size=[img.width, img.height], augment=log, split=split_of(a["account_id"]), elements=els))

# ---------- write tables ----------
def wcsv(name, rows, cols):
    with open(f"{OUT}/{name}", "w", newline="") as f: w = csv.writer(f); w.writerow(cols); w.writerows(rows)
acols = ["account_id","handle","display_name","bio","join_date","followers","following","posts_count","avatar_file","avatar_group","avatar_edited","is_bot","cluster_id","community_id","is_impersonator","target_account","is_bridge","bridge_between"]
wcsv("accounts.csv", [[a["account_id"], a["handle"], a["display_name"], a["bio"], iso(a["join_day"] * 86400)[:10], a["followers"], a["following"], a["posts_count"],
      avatar_files[a.get("avatar_file_id", a["avatar_group"])], a["avatar_group"], a["avatar_edited"], a["is_bot"], a["cluster_id"], a["community_id"], a["is_impersonator"], a["target_account"], a["is_bridge"], a["bridge_between"]] for a in accounts], acols)
wcsv("edges.csv", [[s, d, t, iso(ts), pl] for s, d, t, ts, pl in edges], ["source","target","type","timestamp","is_planted_coordination"])
wcsv("posts.csv", [[p["post_id"], p["author_id"], p["text"], iso(p["ts"]), p["topic"], p["likes"], p["shares"], p["comments"], "|".join(map(str, p["campaign_clusters"]))] for p in posts], ["post_id","author_id","text","timestamp","topic","likes","shares","comments","campaign_clusters"])
wcsv("comments.csv", [[c["comment_id"], c["post_id"], c["author_id"], c["text"], iso(c["ts"]), c["is_suspicious"], c["cluster_id"], c["difficulty"], c["paraphrase_of"]] for c in sorted(comments, key=lambda c: c["ts"])], ["comment_id","post_id","author_id","text","timestamp","is_suspicious","cluster_id","difficulty_level","paraphrase_of"])
wcsv("events.csv", [list(e) for e in events], ["timestamp","account_id","action","target","is_planted","campaign_id"])
json.dump(ann, open(f"{OUT}/annotations.json", "w"), indent=1)
truth = dict(
    bot_clusters={str(c): dict(difficulty_level=i["level"], members=[m["account_id"] for m in i["members"]], size=len(i["members"]),
                  targeted_posts=[p["post_id"] for p in posts if c in p["campaign_clusters"]]) for c, i in clusters.items()},
    coordinated_account_count=sum(len(i["members"]) for i in clusters.values()),
    impersonators=[dict(impersonator=i["account_id"], target=i["target_account"], impersonator_handle=i["handle"], target_handle=acc[i["target_account"]]["handle"]) for i in impersonators],
    bridge_accounts=[dict(account=handler["account_id"], type="bot_handler", connects=["cluster_0", "cluster_1"]), dict(account=cb["account_id"], type="benign_community_bridge", connects=["community_0", "community_2"])],
    avatar_reuse_groups={str(g): [a["account_id"] for a in accounts if a["avatar_group"] == g] for g in sorted({a["avatar_group"] for a in accounts}) if sum(1 for a in accounts if a["avatar_group"] == g) > 1},
    suspicious_comment_count=sum(c["is_suspicious"] for c in comments), total_comments=len(comments),
    difficulty_levels={"1": "identical copy-paste", "2": "paraphrased templates, tight timing", "3": "human-like prefix, staggered timing, realistic accounts", "4": "on-topic comments with subtle promotion, spread over 12h"})
json.dump(truth, open(f"{OUT}/ground_truth.json", "w"), indent=1)
print(dict(accounts=len(accounts), bots=sum(a["is_bot"] for a in accounts), impersonators=len(impersonators), posts=len(posts), comments=len(comments), suspicious=truth["suspicious_comment_count"], edges=len(edges), events=len(events), images=len(ann)))
