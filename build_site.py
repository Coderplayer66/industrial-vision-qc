"""Build the static GitHub Pages showcase (docs/index.html) for industrial-vision-qc.

Exports real metal casting input samples, annotated AOI results, and 6-stage OpenCV
intermediate visuals (Original, CLAHE, Cavity Mask, Polar Unwrap, Rotational Residual
Heatmap, AOI Verdict), then writes docs/index.html matching the unified portfolio design.

Usage:
    python3 build_site.py
"""

from __future__ import annotations

import csv
import html
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import yaml

from src.main import inspect_image

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
IN_DIR = DOCS / "assets" / "inputs"
OUT_DIR = DOCS / "assets" / "outputs"
STEPS_DIR = DOCS / "assets" / "steps"
TEST_DIR = ROOT / "data" / "test"
CONFIG_PATH = ROOT / "config" / "config.yaml"
LABELS_PATH = ROOT / "data" / "labels.csv"
REPORT_PATH = ROOT / "outputs" / "reports" / "inspection_report.csv"
FULL_BENCH_PATH = ROOT / "outputs" / "reports" / "full_heldout_benchmark.json"

REPO_URL = "https://github.com/Coderplayer66/industrial-vision-qc"
V2_REPO_URL = "https://github.com/Coderplayer66/industrial-vision-qc-v2"
ENG_CASE_STUDY_URL = "https://coderplayer66.github.io/smart-manufacturing-portfolio/projects/casting-vision-qa.html"

STEP_DEMOS = [
    ("cast_def_0_4708.jpeg", "Flange Blowhole · Single 2-mm Cavity at 2 o'clock"),
    ("cast_def_0_4971.jpeg", "Multi-Defect · Flange Pinhole + Outer Rim Flash Burrs"),
    ("cast_def_0_8129.jpeg", "Rim Flash & Lip Pit · Heavy Perimeter Burrs + Inner Cavity"),
]

GALLERY_SAMPLES = [
    ("cast_ok_0_661.jpeg", "Impeller #661 · Bright Fixture", "PASS", "clean"),
    ("cast_ok_0_645.jpeg", "Impeller #645 · Grey Fixture", "PASS", "clean"),
    ("cast_ok_0_8079.jpeg", "Impeller #8079 · Close-Up", "PASS", "clean"),
    ("cast_def_0_4708.jpeg", "Impeller #4708 · Flange Blowhole", "FAIL", "pinhole_blowhole"),
    ("cast_def_0_5302.jpeg", "Impeller #5302 · Shrinkage Pinhole", "FAIL", "pinhole_blowhole"),
    ("cast_def_0_7126.jpeg", "Impeller #7126 · Inner-Flange Cavity", "FAIL", "pinhole_blowhole"),
    ("cast_def_0_4971.jpeg", "Impeller #4971 · Pinhole + Rim Burrs", "FAIL", "rim_burr"),
    ("cast_def_0_8129.jpeg", "Impeller #8129 · Rim Flash + Lip Pit", "FAIL", "lip_cavity"),
]


def export_real_casting_assets(config: dict) -> None:
    """Copy real gallery inputs and export annotated AOI + 6-stage pipeline PNGs."""
    for directory in (IN_DIR, OUT_DIR, STEPS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    needed = {name for name, _, _, _ in GALLERY_SAMPLES} | {name for name, _ in STEP_DEMOS}
    for fname in sorted(needed):
        src = TEST_DIR / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing real casting image: {src}")
        shutil.copy2(src, IN_DIR / fname)
        res = inspect_image(src, config, output_dir=OUT_DIR)

        if any(fname == s for s, _ in STEP_DEMOS):
            stem = Path(fname).stem
            prep = res["preprocessed"]
            diag = res["diagnostics"]
            cv2.imwrite(str(STEPS_DIR / f"{stem}_clahe.png"), prep["clahe"])
            cv2.imwrite(str(STEPS_DIR / f"{stem}_cavity.png"), prep["closed"])
            cv2.imwrite(str(STEPS_DIR / f"{stem}_polar.png"), diag["polar_vis"])
            cv2.imwrite(str(STEPS_DIR / f"{stem}_residual.png"), diag["residual_vis"])
            cv2.imwrite(str(STEPS_DIR / f"{stem}_annotated.png"), res["annotated_image"])


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    export_real_casting_assets(config)

    full_bench = json.loads(FULL_BENCH_PATH.read_text(encoding="utf-8"))

    with LABELS_PATH.open(encoding="utf-8", newline="") as f:
        truth_map = {r["image_name"]: r["label"] for r in csv.DictReader(f)}

    with REPORT_PATH.open(encoding="utf-8", newline="") as f:
        report_rows = list(csv.DictReader(f))

    row_by_name = {r["image_name"]: r for r in report_rows}
    total = len(report_rows)
    tp = sum(1 for r in report_rows if truth_map.get(r["image_name"]) == "FAIL" and r["result"] == "FAIL")
    tn = sum(1 for r in report_rows if truth_map.get(r["image_name"]) == "PASS" and r["result"] == "PASS")
    fp = sum(1 for r in report_rows if truth_map.get(r["image_name"]) == "PASS" and r["result"] == "FAIL")
    fn = sum(1 for r in report_rows if truth_map.get(r["image_name"]) == "FAIL" and r["result"] == "PASS")
    repo_acc = ((tp + tn) / total * 100.0) if total else 0.0

    # Defect tag distribution across the 60-image committed real split
    tag_counts = Counter()
    for r in report_rows:
        if r["defect_types"] == "none":
            tag_counts["none (PASS)"] += 1
        else:
            for t in r["defect_types"].split(","):
                tag_counts[t.strip()] += 1
    dist_bars = []
    for dtype, cnt in tag_counts.most_common():
        pct = cnt / total * 100.0 if total else 0.0
        color = "#10b981" if dtype.startswith("none") else "#ef4444"
        dist_bars.append(
            f"<div class='bar-row'>"
            f"<div class='bar-meta'><code>{html.escape(dtype)}</code><span>{cnt} / {total} ({pct:.1f}%)</span></div>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{min(pct, 100.0):.1f}%;background:{color}'></div></div>"
            f"</div>"
        )

    # Interactive 6-stage real-casting AOI pipeline strips
    step_tabs = []
    step_panels = []
    for idx, (fname, label) in enumerate(STEP_DEMOS):
        stem = Path(fname).stem
        act = " active" if idx == 0 else ""
        short_lbl = label.split(" · ")[0]
        step_tabs.append(f"<button class='tab-btn{act}' onclick='showStepDemo({idx}, this)'>{html.escape(short_lbl)}</button>")
        frames = [
            ("1. Real Input", f"assets/inputs/{fname}", "512×512 Factory Photo"),
            ("2. CLAHE Norm", f"assets/steps/{stem}_clahe.png", "Illumination Norm"),
            ("3. Cavity Mask", f"assets/steps/{stem}_cavity.png", "Inner Anchor"),
            ("4. Polar Unwrap", f"assets/steps/{stem}_polar.png", "360° × r (Dual-Center)"),
            ("5. Residual Map", f"assets/steps/{stem}_residual.png", "Angular-Bg Subtracted"),
            ("6. AOI Verdict", f"assets/steps/{stem}_annotated.png", "Cartesian BBoxes"),
        ]
        frame_cards = "".join(
            f"<div class='step-frame'>"
            f"<img src='{html.escape(path)}' alt='{html.escape(t)}' loading='lazy' />"
            f"<div class='sf-title'>{html.escape(t)}</div>"
            f"<div class='sf-sub'>{html.escape(sub)}</div>"
            f"</div>"
            for t, path, sub in frames
        )
        step_panels.append(
            f"<div class='step-panel{act}' data-step='{idx}'>"
            f"<div class='step-caption'>{html.escape(label)} (<code>{html.escape(fname)}</code>)</div>"
            f"<div class='step-strip'>{frame_cards}</div>"
            f"</div>"
        )

    # Visual Defect Inspection Gallery (real casting photos)
    gallery_cards = []
    for fname, caption, expected, defect_cat in GALLERY_SAMPLES:
        stem = Path(fname).stem
        r = row_by_name.get(fname, {})
        verdict = r.get("result", expected)
        badge_cls = "pass" if verdict == "PASS" else "fail"
        diam = f"OD {r.get('outer_diameter_mm', '-')} mm"
        defects = r.get("defect_types", "none")
        reason = r.get("reason", "")
        in_src = f"assets/inputs/{fname}"
        out_src = f"assets/outputs/{stem}_result.png"
        cat_label = "Normal Casting" if expected == "PASS" else "Defective Casting"
        gallery_cards.append(
            f"""<article class="gcard" data-verdict="{html.escape(verdict)}" data-defect="{html.escape(defects)}">
  <div class="ghead">
    <div><div class="gpart">{html.escape(cat_label)}</div><strong>{html.escape(caption)}</strong></div>
    <span class="badge {badge_cls}">{html.escape(verdict)}</span>
  </div>
  <div class="gimg-wrap" onclick="openLightbox('{html.escape(in_src)}','{html.escape(out_src)}','{html.escape(caption)}','{html.escape(diam)} · {html.escape(reason)}')">
    <img src="{html.escape(out_src)}" data-in="{html.escape(in_src)}" data-out="{html.escape(out_src)}" data-mode="out" alt="{html.escape(caption)}" loading="lazy" />
    <span class="zoom-hint">Click to zoom side-by-side</span>
  </div>
  <div class="gfoot">
    <div class="gmeta"><code>{html.escape(diam)}</code> · <code>{html.escape(defects)}</code></div>
    <button class="flip-btn" type="button" onclick="toggleCardImg(this)">Show Input</button>
  </div>
</article>"""
        )

    cfg_rows = "".join(
        f"<tr><td><code>{html.escape(str(k))}</code></td><td><code>{html.escape(str(v))}</code></td></tr>"
        for k, v in config.items()
    )

    table_rows = []
    for r in report_rows:
        img_name = r["image_name"]
        truth = truth_map.get(img_name, "-")
        pred = r["result"]
        b_cls = "pass" if pred == "PASS" else "fail"
        match_tag = "OK" if truth == pred else ("FP" if pred == "FAIL" else "FN")
        row_cls = "" if truth == pred else " class='err-row'"
        table_rows.append(
            f"<tr data-res='{html.escape(pred)}' data-match='{match_tag}'{row_cls}>"
            f"<td><code>{html.escape(img_name)}</code></td>"
            f"<td>{html.escape(truth)}</td>"
            f"<td><span class='badge {b_cls}'>{html.escape(pred)}</span></td>"
            f"<td>{html.escape(r['outer_diameter_mm'])} / {html.escape(r['cavity_diameter_mm'])}</td>"
            f"<td>{html.escape(r['pit_peak'])} / {html.escape(r['lip_peak'])}</td>"
            f"<td>{html.escape(r['rim_area_px'])} / {html.escape(r['rim_roughness_px'])}</td>"
            f"<td><code>{html.escape(r['defect_types'])}</code></td>"
            f"<td class='reason'>{html.escape(r['reason'])}</td>"
            "</tr>"
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Industrial Vision QC — Real Metal Casting OpenCV AOI</title>
<style>
  :root {{
    --bg:#f5f4f0; --surface:#ffffff; --subtle:#f0efe9;
    --ink:#14171a; --muted:#374151; --faint:#525962;
    --accent:#0f766e; --accent-dark:#115e59; --accent-soft:#e6f4f1;
    --border:#e5e3dc; --pass-bg:#dcfce7; --pass-fg:#166534; --fail-bg:#fee2e2; --fail-fg:#991b1b;
    --warn-bg:#fef3c7; --warn-fg:#92400e;
    --shadow:0 1px 3px rgba(15,23,42,.05), 0 8px 24px rgba(15,23,42,.04);
  }}
  * {{ box-sizing:border-box; }}
  html {{ scroll-behavior:smooth; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); line-height:1.6; }}
  a {{ color:var(--accent-dark); }}

  /* Sticky Navbar (Shared Portfolio Design System) */
  :focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; border-radius:4px; }}
  section[id] {{ scroll-margin-top:76px; }}
  .topbar {{ position:sticky; top:0; z-index:40; background:rgba(245,244,240,.94); backdrop-filter:blur(10px); border-bottom:1px solid var(--border); }}
  .topbar-inner {{ max-width:1160px; margin:0 auto; padding:.65rem 1.25rem; display:flex; align-items:center; justify-content:space-between; gap:.75rem; }}
  .brand {{ font-weight:700; color:var(--ink); text-decoration:none; font-size:.95rem; display:flex; align-items:center; gap:.5rem; white-space:nowrap; flex-shrink:0; }}
  .brand-dot {{ width:9px; height:9px; border-radius:50%; background:var(--accent); display:inline-block; }}
  .nav-links {{ display:flex; flex-wrap:wrap; align-items:center; gap:.4rem; }}
  .nav-pill {{ text-decoration:none; color:var(--muted); font-size:.84rem; font-weight:600; padding:.36rem .75rem; border-radius:7px; transition:all .15s; white-space:nowrap; }}
  @media (max-width:720px) {{ .nav-links {{ flex-wrap:nowrap; overflow-x:auto; scrollbar-width:none; }} .nav-links::-webkit-scrollbar {{ display:none; }} }}
  .nav-pill:hover {{ background:var(--subtle); color:var(--ink); }}
  .nav-pill.current {{ background:var(--accent-soft); color:var(--accent-dark); }}
  .nav-cta {{ background:var(--ink); color:#fff; text-decoration:none; font-size:.82rem; font-weight:600; padding:.38rem .85rem; border-radius:7px; }}
  .nav-cta:hover {{ opacity:.9; }}

  .wrap {{ max-width:1160px; margin:0 auto; padding:0 1.25rem; }}

  /* Hero + Interactive Compare Slider */
  .hero {{ padding:2.5rem 0 2.1rem; }}
  .hero-grid {{ display:grid; grid-template-columns:1.08fr .92fr; gap:2rem; align-items:center; }}
  @media (max-width:900px) {{ .hero-grid {{ grid-template-columns:1fr; }} }}
  .eyebrow {{ display:inline-block; font-size:.76rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:var(--accent-dark); background:var(--accent-soft); padding:.26rem .7rem; border-radius:999px; margin-bottom:.8rem; }}
  h1 {{ margin:0 0 .75rem; font-size:2.2rem; line-height:1.15; letter-spacing:-.02em; }}
  .hero-sub {{ color:var(--muted); font-size:1rem; margin:0 0 1.2rem; max-width:56ch; }}
  .hero-actions {{ display:flex; flex-wrap:wrap; gap:.65rem; margin-bottom:1.25rem; }}
  .btn-primary {{ background:var(--accent); color:#fff; text-decoration:none; padding:.6rem 1.15rem; border-radius:8px; font-weight:600; font-size:.92rem; }}
  .btn-primary:hover {{ background:var(--accent-dark); }}
  .btn-ghost {{ background:var(--surface); color:var(--ink); border:1px solid var(--border); text-decoration:none; padding:.58rem 1.05rem; border-radius:8px; font-weight:600; font-size:.9rem; }}
  .btn-ghost:hover {{ background:var(--subtle); }}
  .hero-kpis {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.65rem; }}
  @media (max-width:600px) {{ .hero-kpis {{ grid-template-columns:repeat(2,1fr); }} }}
  .hkpi {{ background:var(--surface); border:1px solid var(--border); border-radius:9px; padding:.65rem .8rem; }}
  .hkpi .n {{ font-size:1.12rem; font-weight:800; color:var(--ink); }}
  .hkpi .l {{ font-size:.73rem; color:var(--faint); font-weight:600; }}

  .slider-box {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:.85rem; box-shadow:var(--shadow); }}
  .compare-stage {{ position:relative; width:100%; aspect-ratio:1/1; max-height:420px; margin:0 auto; overflow:hidden; border-radius:10px; border:1px solid var(--border); background:#0f172a; user-select:none; }}
  .compare-stage img {{ position:absolute; inset:0; width:100%; height:100%; object-fit:contain; display:block; }}
  .compare-after {{ clip-path:inset(0 0 0 50%); }}
  .compare-divider {{ position:absolute; top:0; bottom:0; left:50%; width:2px; background:var(--accent); pointer-events:none; box-shadow:0 0 0 1px rgba(255,255,255,.7); }}
  .compare-tag {{ position:absolute; top:10px; padding:.18rem .55rem; border-radius:6px; font-size:.73rem; font-weight:700; background:rgba(15,23,42,.78); color:#fff; pointer-events:none; }}
  .compare-tag.left {{ left:10px; }}
  .compare-tag.right {{ right:10px; }}
  .slider-controls {{ display:flex; align-items:center; justify-content:space-between; gap:.75rem; margin-top:.65rem; flex-wrap:wrap; }}
  .slider-range {{ flex:1; min-width:140px; accent-color:var(--accent); cursor:ew-resize; }}
  .mini-pills {{ display:flex; gap:.35rem; flex-wrap:wrap; }}
  .mpill {{ border:1px solid var(--border); background:var(--subtle); font-size:.75rem; font-weight:600; padding:.24rem .6rem; border-radius:6px; cursor:pointer; color:var(--muted); }}
  .mpill.active {{ background:var(--ink); color:#fff; border-color:var(--ink); }}

  /* Sections */
  section {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:1.75rem; margin-bottom:1.6rem; box-shadow:var(--shadow); }}
  .sec-head {{ display:flex; flex-wrap:wrap; align-items:baseline; justify-content:space-between; gap:.5rem; margin-bottom:1.1rem; border-bottom:1px solid var(--border); padding-bottom:.75rem; }}
  .sec-head h2 {{ margin:0; font-size:1.3rem; letter-spacing:-.01em; }}
  .sec-sub {{ color:var(--faint); font-size:.88rem; }}

  /* 6-Stage Strip */
  .tabs {{ display:flex; flex-wrap:wrap; gap:.45rem; margin-bottom:1rem; }}
  .tab-btn {{ border:1px solid var(--border); background:var(--subtle); color:var(--muted); padding:.4rem .85rem; border-radius:8px; font-size:.83rem; font-weight:600; cursor:pointer; }}
  .tab-btn.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
  .step-panel {{ display:none; }}
  .step-panel.active {{ display:block; }}
  .step-caption {{ font-size:.88rem; font-weight:600; color:var(--ink); margin-bottom:.7rem; }}
  .step-strip {{ display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:.65rem; }}
  @media (max-width:920px) {{ .step-strip {{ grid-template-columns:repeat(3,1fr); }} }}
  @media (max-width:520px) {{ .step-strip {{ grid-template-columns:repeat(2,1fr); }} }}
  .step-frame {{ background:var(--subtle); border:1px solid var(--border); border-radius:9px; padding:.45rem; text-align:center; }}
  .step-frame img {{ width:100%; aspect-ratio:1/1; object-fit:cover; border-radius:6px; border:1px solid var(--border); display:block; background:#0f172a; }}
  .sf-title {{ font-size:.78rem; font-weight:700; margin-top:.35rem; }}
  .sf-sub {{ font-family:ui-monospace,Menlo,monospace; font-size:.7rem; color:var(--faint); }}

  /* Curated Gallery (Clean Flip + Lightbox) */
  .gallery-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(255px,1fr)); gap:1rem; }}
  .gcard {{ border:1px solid var(--border); border-radius:12px; background:#fcfcfd; overflow:hidden; display:flex; flex-direction:column; transition:transform .15s, box-shadow .15s; }}
  .gcard:hover {{ transform:translateY(-2px); box-shadow:var(--shadow); }}
  .ghead {{ padding:.75rem .9rem; display:flex; justify-content:space-between; align-items:flex-start; gap:.5rem; }}
  .gpart {{ font-size:.7rem; font-weight:700; text-transform:uppercase; color:var(--faint); }}
  .gimg-wrap {{ position:relative; cursor:zoom-in; background:#0f172a; border-top:1px solid var(--border); border-bottom:1px solid var(--border); }}
  .gimg-wrap img {{ width:100%; aspect-ratio:1/1; object-fit:cover; display:block; }}
  .zoom-hint {{ position:absolute; bottom:8px; right:8px; background:rgba(15,23,42,.78); color:#fff; font-size:.69rem; padding:.14rem .45rem; border-radius:5px; opacity:0; transition:opacity .15s; }}
  .gimg-wrap:hover .zoom-hint {{ opacity:1; }}
  .gfoot {{ padding:.65rem .9rem; display:flex; align-items:center; justify-content:space-between; gap:.5rem; margin-top:auto; }}
  .gmeta {{ font-size:.75rem; color:var(--muted); }}
  .flip-btn {{ border:1px solid var(--border); background:#fff; color:var(--ink); font-size:.75rem; font-weight:600; padding:.26rem .6rem; border-radius:6px; cursor:pointer; white-space:nowrap; }}
  .flip-btn:hover {{ background:var(--subtle); }}

  /* Benchmark Dashboard */
  .bench-top {{ display:grid; grid-template-columns:1fr 1fr; gap:1.25rem; margin-bottom:1.1rem; }}
  @media (max-width:820px) {{ .bench-top {{ grid-template-columns:1fr; }} }}
  .cm-card {{ background:var(--subtle); border-radius:12px; padding:1rem 1.15rem; }}
  .cm-title {{ font-size:.82rem; font-weight:700; text-transform:uppercase; color:var(--muted); margin-bottom:.7rem; }}
  .cm-grid {{ display:grid; grid-template-columns:92px 1fr 1fr; gap:.45rem; text-align:center; align-items:center; }}
  .cm-hdr {{ font-size:.75rem; font-weight:700; color:var(--faint); }}
  .cm-cell {{ border-radius:8px; padding:.65rem .4rem; font-weight:800; font-size:1.15rem; }}
  .cm-cell span {{ display:block; font-size:.72rem; font-weight:600; opacity:.85; }}
  .cm-hit {{ background:var(--pass-bg); color:var(--pass-fg); border:1px solid #86efac; }}
  .cm-err {{ background:var(--warn-bg); color:var(--warn-fg); border:1px solid #fcd34d; }}
  .cm-foot {{ margin-top:.7rem; font-size:.82rem; color:var(--muted); display:flex; flex-wrap:wrap; gap:.8rem; }}
  .bar-row {{ margin-bottom:.6rem; }}
  .bar-meta {{ display:flex; justify-content:space-between; font-size:.8rem; margin-bottom:.2rem; }}
  .bar-track {{ height:8px; background:#e2e8f0; border-radius:999px; overflow:hidden; }}
  .bar-fill {{ height:100%; border-radius:999px; }}

  .badge {{ display:inline-block; padding:.14rem .55rem; border-radius:999px; font-size:.74rem; font-weight:700; }}
  .badge.pass {{ background:var(--pass-bg); color:var(--pass-fg); }}
  .badge.fail {{ background:var(--fail-bg); color:var(--fail-fg); }}
  .note {{ background:#fffbeb; border-left:4px solid #f59e0b; padding:.85rem 1rem; border-radius:8px; font-size:.87rem; color:#78350f; margin:1rem 0; }}
  .table-scroll {{ max-height:390px; overflow:auto; border:1px solid var(--border); border-radius:10px; margin-top:.7rem; }}
  table {{ width:100%; border-collapse:collapse; font-size:.82rem; }}
  th, td {{ border-bottom:1px solid var(--border); padding:.48rem .65rem; text-align:left; }}
  th {{ position:sticky; top:0; background:var(--subtle); color:var(--ink); border-bottom:2px solid #cbd5e1; font-weight:700; z-index:2; }}
  tr:nth-child(even) {{ background:#f8fafc; }}
  tr.err-row {{ background:#fffbeb; }}
  .reason {{ font-size:.76rem; color:var(--muted); }}
  code {{ background:#e2e8f0; padding:.06rem .28rem; border-radius:4px; font-size:.84em; }}
  pre {{ background:var(--subtle); color:var(--ink); border:1px solid #d4d1c7; border-left:3px solid var(--accent); padding:1rem; border-radius:8px; overflow-x:auto; font-size:.82rem; margin:0; }}
  pre code {{ background:none; color:inherit; }}

  /* Lightbox */
  .lb {{ display:none; position:fixed; inset:0; z-index:80; background:rgba(15,23,42,.82); backdrop-filter:blur(4px); align-items:center; justify-content:center; padding:1.25rem; }}
  .lb.open {{ display:flex; }}
  .lb-box {{ background:#fff; border-radius:14px; max-width:960px; width:100%; padding:1.15rem; }}
  .lb-head {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:.75rem; }}
  .lb-pair {{ display:grid; grid-template-columns:1fr 1fr; gap:.9rem; }}
  @media (max-width:680px) {{ .lb-pair {{ grid-template-columns:1fr; }} }}
  .lb-pair img {{ width:100%; border-radius:8px; border:1px solid var(--border); }}
  footer {{ text-align:center; color:var(--faint); font-size:.84rem; padding:1rem 0 2.5rem; }}
  footer a {{ color:var(--accent-dark); text-decoration:none; font-weight:600; }}
  footer a:hover {{ text-decoration:underline; }}
</style>
</head>
<body>

<nav class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="#"><span class="brand-dot"></span>Industrial Vision QC · V1 Baseline</a>
    <div class="nav-links">
      <a class="nav-pill current" href="#">V1 Polar AOI Demo</a>
      <a class="nav-pill" href="#pipeline">Pipeline</a>
      <a class="nav-pill" href="#gallery">Gallery</a>
      <a class="nav-pill" href="#benchmark">Benchmark</a>
      <a class="nav-pill" href="{ENG_CASE_STUDY_URL}">V1 &rarr; V2 Case Study ↗</a>
      <a class="nav-cta" href="{REPO_URL}" target="_blank">GitHub Repo ↗</a>
    </div>
  </div>
</nav>

<div class="wrap">
  <header class="hero">
    <div class="hero-grid">
      <div>
        <div class="eyebrow">Real Metal Castings · Rule-Based OpenCV AOI</div>
        <h1>Industrial Vision QC</h1>
        <p class="hero-sub">Classical OpenCV automated optical inspection on <strong>real factory submersible pump impeller castings</strong> (512×512 top-view photos): dual-center parallax-corrected localization, polar rotational-median residual filtering for blowholes, lip cavities &amp; rim burrs, YAML PASS/FAIL gating, and Streamlit UI.</p>
        <div class="hero-actions">
          <a class="btn-primary" href="#pipeline">6-Stage Polar AOI Pipeline</a>
          <a class="btn-ghost" href="#gallery">Real Casting Gallery</a>
          <a class="btn-ghost" href="#benchmark">800-Sample Benchmark</a>
        </div>
        <div class="hero-kpis">
          <div class="hkpi"><div class="n">{full_bench['f1_pct']:.1f}% F1</div><div class="l">800 Held-Out Castings</div></div>
          <div class="hkpi"><div class="n">{full_bench['accuracy_pct']:.1f}%</div><div class="l">Unseen Accuracy</div></div>
          <div class="hkpi"><div class="n">{full_bench['avg_latency_ms']:.1f} ms</div><div class="l">CPU Latency (~80 FPS)</div></div>
          <div class="hkpi"><div class="n">7 / 7</div><div class="l">Real-Fixture Tests</div></div>
        </div>
      </div>

      <div class="slider-box">
        <div class="compare-stage">
          <img id="cmpBefore" src="assets/inputs/cast_def_0_4971.jpeg" alt="Real factory metal casting" />
          <img id="cmpAfter" class="compare-after" src="assets/outputs/cast_def_0_4971_result.png" alt="OpenCV AOI annotated result" />
          <div id="cmpLine" class="compare-divider"></div>
          <span class="compare-tag left">Real Factory Photo</span>
          <span class="compare-tag right">OpenCV AOI Overlay</span>
        </div>
        <div class="slider-controls">
          <input id="cmpRange" class="slider-range" type="range" min="0" max="100" value="50" oninput="updateCompare(this.value)" />
          <div class="mini-pills">
            <button class="mpill active" onclick="setHeroSample('cast_def_0_4971', this)">Pinhole + Burrs</button>
            <button class="mpill" onclick="setHeroSample('cast_def_0_4708', this)">Blowhole</button>
            <button class="mpill" onclick="setHeroSample('cast_def_0_8129', this)">Rim Flash</button>
            <button class="mpill" onclick="setHeroSample('cast_ok_0_661', this)">Clean PASS</button>
          </div>
        </div>
      </div>
    </div>
  </header>

  <section id="pipeline">
    <div class="sec-head">
      <h2>1. 6-Stage Polar Rotational-Median AOI Pipeline</h2>
      <span class="sec-sub">Real intermediate masks exported from <code>src/preprocess.py</code>, <code>src/localization.py</code> &amp; <code>src/defect_detection.py</code></span>
    </div>
    <div class="tabs">{''.join(step_tabs)}</div>
    {''.join(step_panels)}
  </section>

  <section id="gallery">
    <div class="sec-head">
      <h2>2. Real Metal Casting Inspection Gallery</h2>
      <span class="sec-sub">Submersible pump impeller castings under bright &amp; grey factory lighting · Flip Input/Result or click to zoom</span>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="filterGallery('ALL', 'ALL', this)">All Samples ({len(GALLERY_SAMPLES)})</button>
      <button class="tab-btn" onclick="filterGallery('PASS', 'ALL', this)">PASS (Clean)</button>
      <button class="tab-btn" onclick="filterGallery('FAIL', 'ALL', this)">FAIL (Defective)</button>
      <button class="tab-btn" onclick="filterGallery('ALL', 'pinhole_blowhole', this)">Blowhole / Pinhole</button>
      <button class="tab-btn" onclick="filterGallery('ALL', 'rim_burr', this)">Rim Burr / Flash</button>
      <button class="tab-btn" onclick="filterGallery('ALL', 'lip_cavity', this)">Inner Lip Pit</button>
    </div>
    <div class="gallery-grid">{''.join(gallery_cards)}</div>
  </section>

  <section id="benchmark">
    <div class="sec-head">
      <h2>3. Out-of-Sample Benchmark &amp; Classical-CV Error Analysis</h2>
      <span class="sec-sub">Pilot Technocast real castings (<code>512×512</code>) · Calibrated on first 500 images, evaluated strictly on 800 unseen castings</span>
    </div>

    <div class="bench-top">
      <div class="cm-card">
        <div class="cm-title">Full Held-Out Evaluation (800 Unseen Real Castings)</div>
        <div class="cm-grid">
          <div></div><div class="cm-hdr">Pred: PASS</div><div class="cm-hdr">Pred: FAIL</div>
          <div class="cm-hdr">Truth: PASS</div><div class="cm-cell cm-hit">{full_bench['tn']}<span>True Negative</span></div><div class="cm-cell cm-err">{full_bench['fp']}<span>False Positive</span></div>
          <div class="cm-hdr">Truth: FAIL</div><div class="cm-cell cm-err">{full_bench['fn']}<span>False Negative</span></div><div class="cm-cell cm-hit">{full_bench['tp']}<span>True Positive</span></div>
        </div>
        <div class="cm-foot">
          <span><strong>Accuracy:</strong> {full_bench['accuracy_pct']:.2f}%</span>
          <span><strong>Precision:</strong> {full_bench['precision_pct']:.1f}%</span>
          <span><strong>Recall:</strong> {full_bench['recall_pct']:.1f}%</span>
          <span><strong>F1:</strong> {full_bench['f1_pct']:.1f}%</span>
        </div>
      </div>
      <div class="cm-card">
        <div class="cm-title">Committed 60-Sample Repo Split Defect Breakdown ({tp + tn}/{total} · {repo_acc:.1f}%)</div>
        {''.join(dist_bars)}
        <details style="margin-top:.75rem">
          <summary style="cursor:pointer;font-size:.82rem;font-weight:700">Inspect <code>config/config.yaml</code> Physical Thresholds</summary>
          <div class="table-scroll" style="max-height:170px"><table><tbody>{cfg_rows}</tbody></table></div>
        </details>
      </div>
    </div>

    <div class="note">
      <strong>Engineering Scope, Real-World Tradeoffs &amp; Attribution:</strong>
      <ul style="margin:.35rem 0 0 1.2rem;padding:0">
        <li><strong>Why polar rotational-median filtering works:</strong> Concentric CNC lathe rings and radial lighting gradients become flat horizontal bands in polar space <code>(θ × r)</code>; subtracting an outlier-clipped angular background isolates true localized casting flaws (pinholes, blowholes, rim burrs) without any trained neural weights.</li>
        <li><strong>Dual-center parallax decoupling:</strong> Fitting the recessed inner cavity center and the raised outer machined flange center independently eliminates 3D camera parallax between the inner groove shadow and outer flange.</li>
        <li><strong>Honest classical-CV ceiling:</strong> On 800 unseen factory photos, rule-based AOI achieves <strong>89.3% precision / 91.2% recall (90.2% F1)</strong> at 12.4 ms/image. Remaining misses (47 FN) are mostly subtle micro-scuffs near lathe-chatter noise floor, while false alarms (58 FP) come from heavy machining chatter or directional rim shadows — motivating a two-stage AOI + lightweight CNN architecture in production.</li>
        <li><strong>Dataset attribution:</strong> Real submersible pump impeller photographs from <em>Casting Product Image Data for Quality Inspection</em> (Pilot Technocast / Ravirajsinh Dabhi, Kaggle), used for non-commercial engineering research and portfolio demonstration.</li>
      </ul>
    </div>

    <div class="tabs" style="margin-bottom:.4rem">
      <button class="tab-btn active" onclick="filterTable('ALL', this)">All Repo Samples ({total})</button>
      <button class="tab-btn" onclick="filterTable('PASS', this)">Pred PASS ({tn + fn})</button>
      <button class="tab-btn" onclick="filterTable('FAIL', this)">Pred FAIL ({tp + fp})</button>
      <button class="tab-btn" onclick="filterTable('ERR', this)">Misclassified FP/FN ({fp + fn})</button>
    </div>
    <div class="table-scroll">
      <table id="reportTable">
        <thead><tr><th>Real Casting Image</th><th>Truth</th><th>Pred</th><th>OD / Cav (mm)</th><th>Pit / Lip Peak</th><th>Rim Area / Grad</th><th>Detected Defects</th><th>Decision Reason</th></tr></thead>
        <tbody>{''.join(table_rows)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <div class="sec-head">
      <h2>4. Run Locally (Batch CLI, Streamlit UI &amp; Real-Fixture Tests)</h2>
    </div>
<pre><code>pip install -r requirements.txt
python -m src.main                           # inspect 60 real castings in data/test &amp; write CSV report
streamlit run app.py                         # launch interactive Streamlit AOI UI (upload or built-in samples)
python -m unittest discover -s tests -v      # run 7 automated unit tests on real casting fixtures</code></pre>
  </section>

  <footer>Industrial Vision QC (V1 Polar OpenCV Baseline) · <a href="{REPO_URL}" target="_blank">V1 GitHub Source</a> · <a href="{V2_REPO_URL}" target="_blank">V2 Anomalib Upgrade</a> · <a href="{ENG_CASE_STUDY_URL}">V1 &rarr; V2 Case Study</a></footer>
</div>

<div id="lb" class="lb" onclick="if(event.target===this)this.classList.remove('open')">
  <div class="lb-box">
    <div class="lb-head"><strong id="lbTitle">Sample Comparison</strong><button class="flip-btn" onclick="document.getElementById('lb').classList.remove('open')">Close ✕</button></div>
    <div class="lb-pair">
      <div><img id="lbIn" src="" alt="Original casting" /><div style="font-size:.78rem;color:var(--faint);margin-top:.3rem">Original Real Factory Casting (512×512)</div></div>
      <div><img id="lbOut" src="" alt="Annotated AOI output" /><div style="font-size:.78rem;color:var(--faint);margin-top:.3rem" id="lbMeta">OpenCV AOI Annotated Output</div></div>
    </div>
  </div>
</div>

<script>
function updateCompare(val) {{
  document.getElementById('cmpAfter').style.clipPath = `inset(0 0 0 ${{val}}%)`;
  document.getElementById('cmpLine').style.left = `${{val}}%`;
}}
function setHeroSample(stem, btn) {{
  document.querySelectorAll('.mpill').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('cmpBefore').src = `assets/inputs/${{stem}}.jpeg`;
  document.getElementById('cmpAfter').src = `assets/outputs/${{stem}}_result.png`;
}}
function showStepDemo(idx, btn) {{
  btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.step-panel').forEach(p => p.classList.toggle('active', Number(p.dataset.step) === idx));
}}
function filterGallery(verdict, defectTag, btn) {{
  btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.gcard').forEach(c => {{
    const okV = (verdict === 'ALL' || c.dataset.verdict === verdict);
    const okD = (defectTag === 'ALL' || c.dataset.defect.includes(defectTag));
    c.style.display = (okV && okD) ? '' : 'none';
  }});
}}
function toggleCardImg(btn) {{
  const card = btn.closest('.gcard');
  const img = card.querySelector('img');
  if (img.dataset.mode === 'out') {{
    img.src = img.dataset.in; img.dataset.mode = 'in'; btn.textContent = 'Show Result';
  }} else {{
    img.src = img.dataset.out; img.dataset.mode = 'out'; btn.textContent = 'Show Input';
  }}
}}
function openLightbox(inSrc, outSrc, title, meta) {{
  document.getElementById('lbIn').src = inSrc;
  document.getElementById('lbOut').src = outSrc;
  document.getElementById('lbTitle').textContent = title;
  document.getElementById('lbMeta').textContent = meta;
  document.getElementById('lb').classList.add('open');
}}
function filterTable(mode, btn) {{
  btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('#reportTable tbody tr').forEach(tr => {{
    if (mode === 'ALL') tr.style.display = '';
    else if (mode === 'ERR') tr.style.display = (tr.dataset.match !== 'OK') ? '' : 'none';
    else tr.style.display = (tr.dataset.res === mode) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print("Built real-casting showcase at:", DOCS / "index.html")


if __name__ == "__main__":
    main()
