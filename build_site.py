"""Build the static GitHub Pages showcase (docs/index.html) for industrial-vision-qc.

Exports intermediate OpenCV pipeline masks (gray, binary, edges, closed, annotated)
via src/preprocess.py, src/localization.py, and src/defect_detection.py, then writes
a single-file static showcase matching the unified portfolio design system.

Usage:
    python3 build_site.py
"""

from __future__ import annotations

import csv
import html
from collections import Counter
from pathlib import Path

import cv2
import yaml

from src.decision import make_decision
from src.defect_detection import detect_defects
from src.localization import locate_part
from src.measurement import measure_part
from src.preprocess import preprocess_image

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
STEPS_DIR = DOCS / "assets" / "steps"
CONFIG_PATH = ROOT / "config" / "config.yaml"
LABELS_PATH = ROOT / "data" / "labels.csv"
REPORT_PATH = ROOT / "outputs" / "reports" / "inspection_report.csv"

REPO_URL = "https://github.com/Coderplayer66/industrial-vision-qc"
PORTFOLIO_URL = "https://coderplayer66.github.io/hk-web3-portfolio/"
DD_AGENT_URL = "https://coderplayer66.github.io/due-diligence-agent/"
TICKET_AGENT_URL = "https://github.com/Coderplayer66/ticket-agent"

STEP_DEMOS = [
    ("fail_001_black_spot", "Metal Plate · Black Spots (4 detected, 4 inner holes preserved)"),
    ("fail_010_scratch", "Washer · Diagonal Scratch (3 boxes, cross-hole overlap)"),
    ("fail_003_edge_chip", "Washer · Edge Chip (Convex hull deficit, 1 center hole preserved)"),
]

GALLERY_SAMPLES = [
    ("pass_000_none", "Washer · Normal", "Washer", "PASS"),
    ("pass_001_none", "Metal Plate · Normal", "Metal Plate", "PASS"),
    ("pass_004_none", "PCB · Normal", "PCB", "PASS"),
    ("fail_001_black_spot", "Metal Plate · Black Spots", "Metal Plate", "FAIL"),
    ("fail_003_edge_chip", "Washer · Edge Chip", "Washer", "FAIL"),
    ("fail_004_edge_chip", "Metal Plate · Edge Chip", "Metal Plate", "FAIL"),
    ("fail_010_scratch", "Washer · Scratch", "Washer", "FAIL"),
    ("fail_000_stain", "PCB · Dark Stain", "PCB", "FAIL"),
]


def export_pipeline_steps(config: dict) -> None:
    """Export real intermediate OpenCV stage PNGs for key samples."""
    STEPS_DIR.mkdir(parents=True, exist_ok=True)
    for stem, _ in STEP_DEMOS:
        src_img = DOCS / "assets" / "inputs" / f"{stem}.png"
        if not src_img.exists():
            continue
        image = cv2.imread(str(src_img))
        prep = preprocess_image(image, config)
        loc = locate_part(image, prep, config)
        meas = measure_part(loc, config)
        defects, annotated = detect_defects(image, prep, loc, config)
        dec = make_decision(meas, defects, config)
        status_color = (0, 180, 0) if dec["result"] == "PASS" else (0, 0, 255)
        cv2.putText(annotated, dec["result"], (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)

        for key in ["gray", "binary", "edges", "closed"]:
            cv2.imwrite(str(STEPS_DIR / f"{stem}_{key}.png"), prep[key])
        cv2.imwrite(str(STEPS_DIR / f"{stem}_annotated.png"), annotated)


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    export_pipeline_steps(config)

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
    acc_pct = ((tp + tn) / total * 100.0) if total else 0.0

    type_counts = Counter(r["defect_types"] for r in report_rows)
    dist_bars = []
    for dtype, cnt in type_counts.most_common():
        pct = cnt / total * 100.0 if total else 0.0
        color = "#10b981" if dtype == "none" else "#ef4444"
        dist_bars.append(
            f"<div class='bar-row'>"
            f"<div class='bar-meta'><code>{html.escape(dtype)}</code><span>{cnt} / {total} ({pct:.1f}%)</span></div>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{pct:.1f}%;background:{color}'></div></div>"
            f"</div>"
        )

    step_tabs = []
    step_panels = []
    for idx, (stem, label) in enumerate(STEP_DEMOS):
        act = " active" if idx == 0 else ""
        step_tabs.append(
            f"<button class='tab-btn{act}' onclick='showStepDemo({idx}, this)'>"
            f"{html.escape(label.split(' · ')[0])}: {html.escape(label.split(' · ')[1].split(' (')[0])}"
            f"</button>"
        )
        frames = [
            ("1. Original", f"assets/inputs/{stem}.png", "640×480 BGR"),
            ("2. Grayscale + Blur", f"assets/steps/{stem}_gray.png", "Gaussian 5×5"),
            ("3. Binary Inv", f"assets/steps/{stem}_binary.png", f"Thresh {config.get('threshold_value', 220)}"),
            ("4. Canny Edges", f"assets/steps/{stem}_edges.png", f"{config.get('canny_low', 50)}/{config.get('canny_high', 150)}"),
            ("5. Morph Close", f"assets/steps/{stem}_closed.png", "5×5 Open+Close"),
            ("6. Verdict", f"assets/steps/{stem}_annotated.png", "BBoxes + PASS/FAIL"),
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
            f"<div class='step-caption'>{html.escape(label)}</div>"
            f"<div class='step-strip'>{frame_cards}</div>"
            f"</div>"
        )

    gallery_cards = []
    for stem, caption, part_type, expected in GALLERY_SAMPLES:
        fname = f"{stem}.png"
        r = row_by_name.get(fname, {})
        verdict = r.get("result", expected)
        badge_cls = "pass" if verdict == "PASS" else "fail"
        dims = f"{r.get('length_mm', '-')} × {r.get('width_mm', '-')} mm"
        defects = r.get("defect_types", "none")
        reason = r.get("reason", "")
        in_src = f"assets/inputs/{fname}"
        out_src = f"assets/outputs/{stem}_result.png"
        gallery_cards.append(
            f"""<article class="gcard" data-verdict="{html.escape(verdict)}" data-part="{html.escape(part_type)}">
  <div class="ghead">
    <div><div class="gpart">{html.escape(part_type)}</div><strong>{html.escape(caption)}</strong></div>
    <span class="badge {badge_cls}">{html.escape(verdict)}</span>
  </div>
  <div class="gimg-wrap" onclick="openLightbox('{html.escape(in_src)}','{html.escape(out_src)}','{html.escape(caption)}','{html.escape(dims)} · {html.escape(reason)}')">
    <img src="{html.escape(out_src)}" data-in="{html.escape(in_src)}" data-out="{html.escape(out_src)}" data-mode="out" alt="{html.escape(caption)}" loading="lazy" />
    <span class="zoom-hint">Click to zoom side-by-side</span>
  </div>
  <div class="gfoot">
    <div class="gmeta"><code>{html.escape(dims)}</code> · Defects: <code>{html.escape(defects)}</code></div>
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
        table_rows.append(
            f"<tr data-res='{html.escape(pred)}'>"
            f"<td><code>{html.escape(img_name)}</code></td>"
            f"<td>{html.escape(truth)}</td>"
            f"<td><span class='badge {b_cls}'>{html.escape(pred)}</span></td>"
            f"<td>{html.escape(r['length_mm'])} × {html.escape(r['width_mm'])}</td>"
            f"<td>{html.escape(r['area_mm2'])}</td>"
            f"<td>{html.escape(r['defect_count'])}</td>"
            f"<td><code>{html.escape(r['defect_types'])}</code></td>"
            f"<td class='reason'>{html.escape(r['reason'])}</td>"
            "</tr>"
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Industrial Vision QC — Rule-Based OpenCV Inspection Prototype</title>
<style>
  :root {{
    --bg:#f8fafc; --surface:#ffffff; --subtle:#f1f5f9;
    --ink:#0f172a; --muted:#475569; --faint:#64748b;
    --accent:#0284c7; --accent-dark:#0369a1; --accent-soft:#e0f2fe;
    --border:#e2e8f0; --pass-bg:#dcfce7; --pass-fg:#166534; --fail-bg:#fee2e2; --fail-fg:#991b1b;
    --shadow:0 1px 3px rgba(15,23,42,.05), 0 8px 24px rgba(15,23,42,.04);
  }}
  * {{ box-sizing:border-box; }}
  html {{ scroll-behavior:smooth; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); line-height:1.6; }}
  a {{ color:var(--accent-dark); }}

  /* Sticky Navbar (Shared Portfolio Design System) */
  .topbar {{ position:sticky; top:0; z-index:40; background:rgba(255,255,255,.92); backdrop-filter:blur(10px); border-bottom:1px solid var(--border); }}
  .topbar-inner {{ max-width:1160px; margin:0 auto; padding:.65rem 1.25rem; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:.75rem; }}
  .brand {{ font-weight:700; color:var(--ink); text-decoration:none; font-size:.95rem; display:flex; align-items:center; gap:.5rem; }}
  .brand-dot {{ width:9px; height:9px; border-radius:50%; background:var(--accent); display:inline-block; }}
  .nav-links {{ display:flex; flex-wrap:wrap; align-items:center; gap:.45rem; }}
  .nav-pill {{ text-decoration:none; color:var(--muted); font-size:.84rem; font-weight:600; padding:.36rem .75rem; border-radius:7px; transition:all .15s; }}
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
  .btn-primary {{ background:var(--accent); color:#fff; text-decoration:none; padding:.6rem 1.15rem; border-radius:8px; font-weight:600; font-size:.92rem; box-shadow:0 2px 8px rgba(2,132,199,.25); }}
  .btn-primary:hover {{ background:var(--accent-dark); }}
  .btn-ghost {{ background:var(--surface); color:var(--ink); border:1px solid var(--border); text-decoration:none; padding:.58rem 1.05rem; border-radius:8px; font-weight:600; font-size:.9rem; }}
  .btn-ghost:hover {{ background:var(--subtle); }}
  .hero-kpis {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.65rem; }}
  @media (max-width:600px) {{ .hero-kpis {{ grid-template-columns:repeat(2,1fr); }} }}
  .hkpi {{ background:var(--surface); border:1px solid var(--border); border-radius:9px; padding:.65rem .8rem; }}
  .hkpi .n {{ font-size:1.12rem; font-weight:800; color:var(--ink); }}
  .hkpi .l {{ font-size:.73rem; color:var(--faint); font-weight:600; }}

  .slider-box {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:.85rem; box-shadow:var(--shadow); }}
  .compare-stage {{ position:relative; width:100%; aspect-ratio:4/3; overflow:hidden; border-radius:10px; border:1px solid var(--border); background:#f1f5f9; user-select:none; }}
  .compare-stage img {{ position:absolute; inset:0; width:100%; height:100%; object-fit:cover; display:block; }}
  .compare-after {{ clip-path:inset(0 0 0 50%); }}
  .compare-divider {{ position:absolute; top:0; bottom:0; left:50%; width:2px; background:var(--accent); pointer-events:none; box-shadow:0 0 0 1px rgba(255,255,255,.7); }}
  .compare-tag {{ position:absolute; top:10px; padding:.18rem .55rem; border-radius:6px; font-size:.73rem; font-weight:700; background:rgba(15,23,42,.75); color:#fff; pointer-events:none; }}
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
  .step-frame img {{ width:100%; aspect-ratio:4/3; object-fit:cover; border-radius:6px; border:1px solid var(--border); display:block; }}
  .sf-title {{ font-size:.78rem; font-weight:700; margin-top:.35rem; }}
  .sf-sub {{ font-family:ui-monospace,Menlo,monospace; font-size:.7rem; color:var(--faint); }}

  /* Curated Gallery (Clean Flip + Lightbox) */
  .gallery-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(265px,1fr)); gap:1rem; }}
  .gcard {{ border:1px solid var(--border); border-radius:12px; background:#fcfcfd; overflow:hidden; display:flex; flex-direction:column; transition:transform .15s, box-shadow .15s; }}
  .gcard:hover {{ transform:translateY(-2px); box-shadow:var(--shadow); }}
  .ghead {{ padding:.75rem .9rem; display:flex; justify-content:space-between; align-items:flex-start; gap:.5rem; }}
  .gpart {{ font-size:.7rem; font-weight:700; text-transform:uppercase; color:var(--faint); }}
  .gimg-wrap {{ position:relative; cursor:zoom-in; background:var(--subtle); border-top:1px solid var(--border); border-bottom:1px solid var(--border); }}
  .gimg-wrap img {{ width:100%; aspect-ratio:4/3; object-fit:cover; display:block; }}
  .zoom-hint {{ position:absolute; bottom:8px; right:8px; background:rgba(15,23,42,.72); color:#fff; font-size:.69rem; padding:.14rem .45rem; border-radius:5px; opacity:0; transition:opacity .15s; }}
  .gimg-wrap:hover .zoom-hint {{ opacity:1; }}
  .gfoot {{ padding:.65rem .9rem; display:flex; align-items:center; justify-content:space-between; gap:.5rem; margin-top:auto; }}
  .gmeta {{ font-size:.76rem; color:var(--muted); }}
  .flip-btn {{ border:1px solid var(--border); background:#fff; color:var(--ink); font-size:.75rem; font-weight:600; padding:.26rem .6rem; border-radius:6px; cursor:pointer; white-space:nowrap; }}
  .flip-btn:hover {{ background:var(--subtle); }}

  /* Benchmark Dashboard */
  .bench-top {{ display:grid; grid-template-columns:1fr 1fr; gap:1.25rem; margin-bottom:1.1rem; }}
  @media (max-width:820px) {{ .bench-top {{ grid-template-columns:1fr; }} }}
  .cm-card {{ background:var(--subtle); border-radius:12px; padding:1rem 1.15rem; }}
  .cm-title {{ font-size:.82rem; font-weight:700; text-transform:uppercase; color:var(--muted); margin-bottom:.7rem; }}
  .cm-grid {{ display:grid; grid-template-columns:90px 1fr 1fr; gap:.45rem; text-align:center; align-items:center; }}
  .cm-hdr {{ font-size:.75rem; font-weight:700; color:var(--faint); }}
  .cm-cell {{ border-radius:8px; padding:.65rem .4rem; font-weight:800; font-size:1.15rem; }}
  .cm-cell span {{ display:block; font-size:.72rem; font-weight:600; opacity:.85; }}
  .cm-hit {{ background:var(--pass-bg); color:var(--pass-fg); border:1px solid #86efac; }}
  .cm-zero {{ background:#fff; color:var(--faint); border:1px dashed var(--border); }}
  .bar-row {{ margin-bottom:.6rem; }}
  .bar-meta {{ display:flex; justify-content:space-between; font-size:.8rem; margin-bottom:.2rem; }}
  .bar-track {{ height:8px; background:#e2e8f0; border-radius:999px; overflow:hidden; }}
  .bar-fill {{ height:100%; border-radius:999px; }}

  .badge {{ display:inline-block; padding:.14rem .55rem; border-radius:999px; font-size:.74rem; font-weight:700; }}
  .badge.pass {{ background:var(--pass-bg); color:var(--pass-fg); }}
  .badge.fail {{ background:var(--fail-bg); color:var(--fail-fg); }}
  .note {{ background:#fffbeb; border-left:4px solid #f59e0b; padding:.85rem 1rem; border-radius:8px; font-size:.87rem; color:#78350f; margin:1rem 0; }}
  .table-scroll {{ max-height:380px; overflow:auto; border:1px solid var(--border); border-radius:10px; margin-top:.7rem; }}
  table {{ width:100%; border-collapse:collapse; font-size:.82rem; }}
  th, td {{ border-bottom:1px solid var(--border); padding:.48rem .65rem; text-align:left; }}
  th {{ position:sticky; top:0; background:var(--ink); color:#fff; z-index:2; }}
  tr:nth-child(even) {{ background:#f8fafc; }}
  .reason {{ font-size:.76rem; color:var(--muted); }}
  code {{ background:#e2e8f0; padding:.06rem .28rem; border-radius:4px; font-size:.84em; }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:1rem; border-radius:10px; overflow-x:auto; font-size:.82rem; margin:0; }}
  pre code {{ background:none; color:inherit; }}

  /* Lightbox */
  .lb {{ display:none; position:fixed; inset:0; z-index:80; background:rgba(15,23,42,.8); backdrop-filter:blur(4px); align-items:center; justify-content:center; padding:1.25rem; }}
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
    <a class="brand" href="{PORTFOLIO_URL}"><span class="brand-dot"></span>Kent_XU · Portfolio</a>
    <div class="nav-links">
      <a class="nav-pill" href="{PORTFOLIO_URL}">Web3 &amp; RWA Hub</a>
      <a class="nav-pill" href="{DD_AGENT_URL}">Due Diligence Agent</a>
      <a class="nav-pill current" href="#">Industrial Vision QC</a>
      <a class="nav-pill" href="{TICKET_AGENT_URL}" target="_blank">Ticket Agent</a>
      <a class="nav-cta" href="{REPO_URL}" target="_blank">GitHub Repo ↗</a>
    </div>
  </div>
</nav>

<div class="wrap">
  <header class="hero">
    <div class="hero-grid">
      <div>
        <div class="eyebrow">Rule-Based Computer Vision · OpenCV + Streamlit</div>
        <h1>Industrial Vision QC</h1>
        <p class="hero-sub">PC-local quality inspection prototype using classical OpenCV: <code>RETR_CCOMP</code> contour &amp; inner-hole localization, pixel-to-mm dimensional measurement, rule-based defect detection (black spots, scratches, edge chips), YAML PASS/FAIL gating, and CSV audit reports.</p>
        <div class="hero-actions">
          <a class="btn-primary" href="#pipeline">6-Stage OpenCV Pipeline</a>
          <a class="btn-ghost" href="#gallery">Visual Inspection Gallery</a>
          <a class="btn-ghost" href="#benchmark">24-Sample Benchmark</a>
        </div>
        <div class="hero-kpis">
          <div class="hkpi"><div class="n">{tp + tn}/{total}</div><div class="l">Synthetic Batch</div></div>
          <div class="hkpi"><div class="n">{acc_pct:.0f}%</div><div class="l">Binary Accuracy</div></div>
          <div class="hkpi"><div class="n">6 / 6</div><div class="l">Passing Unit Tests</div></div>
          <div class="hkpi"><div class="n">{html.escape(str(config.get("pixel_per_mm", 10.0)))} px/mm</div><div class="l">Fixed Calibration</div></div>
        </div>
      </div>

      <div class="slider-box">
        <div class="compare-stage">
          <img id="cmpBefore" src="assets/inputs/fail_001_black_spot.png" alt="Original synthetic part" />
          <img id="cmpAfter" class="compare-after" src="assets/outputs/fail_001_black_spot_result.png" alt="OpenCV annotated output" />
          <div id="cmpLine" class="compare-divider"></div>
          <span class="compare-tag left">Original Input</span>
          <span class="compare-tag right">OpenCV Annotated</span>
        </div>
        <div class="slider-controls">
          <input id="cmpRange" class="slider-range" type="range" min="0" max="100" value="50" oninput="updateCompare(this.value)" />
          <div class="mini-pills">
            <button class="mpill active" onclick="setHeroSample('fail_001_black_spot', this)">Black Spot</button>
            <button class="mpill" onclick="setHeroSample('fail_010_scratch', this)">Scratch</button>
            <button class="mpill" onclick="setHeroSample('fail_003_edge_chip', this)">Edge Chip</button>
            <button class="mpill" onclick="setHeroSample('pass_000_none', this)">PASS Washer</button>
          </div>
        </div>
      </div>
    </div>
  </header>

  <section id="pipeline">
    <div class="sec-head">
      <h2>1. 6-Stage OpenCV Pipeline Breakdown</h2>
      <span class="sec-sub">Intermediate masks exported directly from <code>src/preprocess.py</code> &amp; <code>src/localization.py</code></span>
    </div>
    <div class="tabs">{''.join(step_tabs)}</div>
    {''.join(step_panels)}
  </section>

  <section id="gallery">
    <div class="sec-head">
      <h2>2. Visual Defect Inspection Gallery</h2>
      <span class="sec-sub">Filter by verdict or part family · Flip Input/Output in place or click to zoom side-by-side</span>
    </div>
    <div class="tabs">
      <button class="tab-btn active" onclick="filterGallery('ALL', 'ALL', this)">All Samples ({len(GALLERY_SAMPLES)})</button>
      <button class="tab-btn" onclick="filterGallery('PASS', 'ALL', this)">PASS</button>
      <button class="tab-btn" onclick="filterGallery('FAIL', 'ALL', this)">FAIL</button>
      <button class="tab-btn" onclick="filterGallery('ALL', 'Washer', this)">Washer</button>
      <button class="tab-btn" onclick="filterGallery('ALL', 'Metal Plate', this)">Metal Plate</button>
      <button class="tab-btn" onclick="filterGallery('ALL', 'PCB', this)">PCB</button>
    </div>
    <div class="gallery-grid">{''.join(gallery_cards)}</div>
  </section>

  <section id="benchmark">
    <div class="sec-head">
      <h2>3. 24-Sample Benchmark &amp; Error Analysis</h2>
      <span class="sec-sub">Evaluated against <code>data/labels.csv</code> &amp; <code>outputs/reports/inspection_report.csv</code></span>
    </div>

    <div class="bench-top">
      <div class="cm-card">
        <div class="cm-title">2×2 Binary Confusion Matrix (24 Test Samples)</div>
        <div class="cm-grid">
          <div></div><div class="cm-hdr">Pred: PASS</div><div class="cm-hdr">Pred: FAIL</div>
          <div class="cm-hdr">Truth: PASS</div><div class="cm-cell cm-hit">{tn}<span>True Negative</span></div><div class="cm-cell cm-zero">{fp}<span>False Positive</span></div>
          <div class="cm-hdr">Truth: FAIL</div><div class="cm-cell cm-zero">{fn}<span>False Negative</span></div><div class="cm-cell cm-hit">{tp}<span>True Positive</span></div>
        </div>
      </div>
      <div class="cm-card">
        <div class="cm-title">Detected Defect Class Breakdown</div>
        {''.join(dist_bars)}
        <details style="margin-top:.75rem">
          <summary style="cursor:pointer;font-size:.82rem;font-weight:700">Inspect <code>config/config.yaml</code> Thresholds</summary>
          <div class="table-scroll" style="max-height:170px"><table><tbody>{cfg_rows}</tbody></table></div>
        </details>
      </div>
    </div>

    <div class="note">
      <strong>Engineering Scope &amp; Limitations:</strong>
      <ul style="margin:.35rem 0 0 1.2rem;padding:0">
        <li><strong>Synthetic fixed-distance scope:</strong> 24/24 binary accuracy holds on controlled <code>640×480</code> Gaussian-noisy renders with fixed <code>10.0 px/mm</code> scale; factory deployment requires checkerboard perspective calibration and adaptive illumination.</li>
        <li><strong>Subtype overlap:</strong> Dark PCB stains (<code>fail_000_stain</code>) and scratches crossing inner holes (<code>fail_010_scratch</code>) reliably trigger <code>FAIL</code>, but activate overlapping <code>black_spot</code> + <code>scratch</code> tags under fixed threshold <code>70</code> and <code>HoughLinesP</code>.</li>
        <li><strong>Inner-hole hierarchy masking:</strong> <code>locate_part</code> uses <code>cv2.RETR_CCOMP</code> to fill the outer part contour while carving out child inner holes (&gt;100 px), enabling <code>detect_holes</code> (verified on 4-hole plates and 1-hole washers) while excluding empty hole interiors from surface defect scans.</li>
      </ul>
    </div>

    <div class="tabs" style="margin-bottom:.4rem">
      <button class="tab-btn active" onclick="filterTable('ALL', this)">All Rows ({total})</button>
      <button class="tab-btn" onclick="filterTable('PASS', this)">PASS ({tn})</button>
      <button class="tab-btn" onclick="filterTable('FAIL', this)">FAIL ({tp})</button>
    </div>
    <div class="table-scroll">
      <table id="reportTable">
        <thead><tr><th>Image</th><th>Truth</th><th>Pred</th><th>L × W (mm)</th><th>Area (mm²)</th><th>Cnt</th><th>Detected Types</th><th>Decision Reason</th></tr></thead>
        <tbody>{''.join(table_rows)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <div class="sec-head">
      <h2>4. Run Locally (Batch CLI, Streamlit UI &amp; Unit Tests)</h2>
    </div>
<pre><code>pip install -r requirements.txt
python -m src.synthetic_data                 # generate 48 synthetic samples + test split
python -m src.main                           # inspect data/test &amp; write CSV report
streamlit run app.py                         # launch interactive Streamlit inspection UI
python -m unittest discover -s tests -v      # run 6 automated unit tests</code></pre>
  </section>

  <footer><a href="{PORTFOLIO_URL}">Web3 &amp; RWA Hub</a> · <a href="{DD_AGENT_URL}">Due Diligence Agent</a> · <a href="{TICKET_AGENT_URL}" target="_blank">Ticket Agent</a> · <a href="{REPO_URL}" target="_blank">GitHub Source</a></footer>
</div>

<div id="lb" class="lb" onclick="if(event.target===this)this.classList.remove('open')">
  <div class="lb-box">
    <div class="lb-head"><strong id="lbTitle">Sample Comparison</strong><button class="flip-btn" onclick="document.getElementById('lb').classList.remove('open')">Close ✕</button></div>
    <div class="lb-pair">
      <div><img id="lbIn" src="" alt="Input" /><div style="font-size:.78rem;color:var(--faint);margin-top:.3rem">Original Synthetic Input</div></div>
      <div><img id="lbOut" src="" alt="Annotated" /><div style="font-size:.78rem;color:var(--faint);margin-top:.3rem" id="lbMeta">OpenCV Annotated Output</div></div>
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
  document.getElementById('cmpBefore').src = `assets/inputs/${{stem}}.png`;
  document.getElementById('cmpAfter').src = `assets/outputs/${{stem}}_result.png`;
}}
function showStepDemo(idx, btn) {{
  btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.step-panel').forEach(p => p.classList.toggle('active', Number(p.dataset.step) === idx));
}}
function filterGallery(verdict, part, btn) {{
  btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.gcard').forEach(c => {{
    const okV = (verdict === 'ALL' || c.dataset.verdict === verdict);
    const okP = (part === 'ALL' || c.dataset.part === part);
    c.style.display = (okV && okP) ? '' : 'none';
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
function filterTable(status, btn) {{
  btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('#reportTable tbody tr').forEach(tr => {{
    tr.style.display = (status === 'ALL' || tr.dataset.res === status) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print("Built modern showcase at:", DOCS / "index.html")


if __name__ == "__main__":
    main()
