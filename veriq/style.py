"""Look and feel: the CSS and the small HTML blocks used by app.py."""
from html import escape

CSS = """<style>
.stApp {background:
    radial-gradient(900px 420px at 85% -5%, rgba(59,130,246,.18), transparent 65%),
    linear-gradient(rgba(148,163,184,.035) 1px, transparent 1px) 0 0/100% 44px,
    linear-gradient(90deg, rgba(148,163,184,.035) 1px, transparent 1px) 0 0/44px 100%,
    #070b14;}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1180px; padding-top:3rem;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0b1324,#080d18); border-right:1px solid #1b2740;}
[data-testid="stSidebar"] [data-testid="stPageLink"] a {padding:.5rem .7rem; border-radius:10px; transition:background .15s;}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover {background:rgba(59,130,246,.14);}
h1 {letter-spacing:-.02em; font-weight:800 !important;}
h3 {font-weight:700 !important; letter-spacing:-.01em;}
[data-testid="stMetric"] {background:linear-gradient(160deg,#111c33,#0b1222); border:1px solid #1e2c4a;
    border-top:2px solid #3b82f6; border-radius:14px; padding:14px 18px;}
[data-testid="stExpander"] details, [data-testid="stFileUploaderDropzone"] {background:#0d1526; border-color:#1e2c4a; border-radius:14px;}
[data-testid="stFileUploaderDropzone"] {border:1px dashed #33508a; padding:26px;}
.stButton button, .stDownloadButton button {border-radius:10px; font-weight:600;}
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {
    background:linear-gradient(90deg,#2563eb,#3b82f6); border:0; box-shadow:0 6px 20px rgba(37,99,235,.35);}
.stMain [data-testid="stPageLink"] a {display:inline-flex; background:linear-gradient(90deg,#2563eb,#3b82f6);
    padding:.65rem 1.3rem; border-radius:10px; box-shadow:0 6px 20px rgba(37,99,235,.35);}
.stMain [data-testid="stPageLink"] a * {color:#fff !important; font-weight:600;}
.brand {font-size:1.6rem; font-weight:800; letter-spacing:.22em; color:#fff;}
.brand span {color:#3b82f6;}
.tag {color:#7ea6ff; font-size:.82rem; margin-bottom:1.2rem;}
.eyebrow {color:#7ea6ff; font-size:.72rem; letter-spacing:.2em; text-transform:uppercase;}
.hero {border:1px solid #213257; border-radius:20px; padding:38px 40px; margin:6px 0 18px;
    background:linear-gradient(120deg,#12213f 0%,#0b1222 65%); position:relative; overflow:hidden;}
.hero:after {content:""; position:absolute; right:-70px; top:-70px; width:300px; height:300px; border-radius:50%;
    border:1px solid rgba(96,165,250,.25); box-shadow:0 0 0 34px rgba(59,130,246,.05), 0 0 0 74px rgba(59,130,246,.035);}
.hero .title {font-size:2.3rem; line-height:1.15; font-weight:800; color:#fff; max-width:640px; margin:10px 0 12px;}
.hero p {color:#a9b6d0; max-width:600px; margin:0;}
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:14px; margin-bottom:18px;}
.card {background:#0d1526; border:1px solid #1e2c4a; border-radius:16px; padding:20px 22px;}
.card:hover {border-color:#33508a;}
.card .num {font-size:.75rem; font-weight:700; color:#60a5fa; letter-spacing:.14em;}
.card .head {font-weight:700; color:#fff; font-size:1.08rem; margin:8px 0 6px;}
.card .body {color:#a9b6d0; font-size:.92rem; line-height:1.5;}
.verdict {border-radius:18px; padding:24px 28px; border:1px solid; border-left-width:6px; margin-bottom:14px;}
.verdict .name {font-size:1.8rem; font-weight:800; letter-spacing:.03em; margin-top:6px;}
.verdict .file {color:#a9b6d0; font-size:.85rem; word-break:break-all;}
</style>"""

BRAND = ("<div class='brand'>VERI<span>Q</span></div>"
         "<div class='tag'>Don't Just Detect the Fake. Verify the Evidence.</div>")

HERO = ("<div class='hero'><div class='eyebrow'>Deepfake detection &amp; forensic reliability</div>"
        "<div class='title'>Don't Just Detect the Fake. Verify the Evidence.</div>"
        "<p>See which frames raised concern, when they happened, and whether the result "
        "stays stable when the video is degraded.</p></div>")


def cards(items):
    """items: list of (small label, heading, text)."""
    return "<div class='grid'>" + "".join(
        f"<div class='card'><div class='num'>{escape(n)}</div><div class='head'>{escape(h)}</div>"
        f"<div class='body'>{escape(b)}</div></div>" for n, h, b in items) + "</div>"


def verdict(name, filename, colour):
    return (f"<div class='verdict' style='border-color:{colour}; "
            f"background:linear-gradient(100deg,{colour}26,#0d1526 60%)'>"
            f"<div class='eyebrow'>Assessment</div>"
            f"<div class='name' style='color:{colour}'>{escape(name)}</div>"
            f"<div class='file'>{escape(filename)}</div></div>")
