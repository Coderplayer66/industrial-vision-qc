"""Build static GitHub Pages site (docs/index.html) for industrial-vision-qc.

Usage:
    python3 build_site.py
"""

from __future__ import annotations

import csv
import html
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
CONFIG_PATH = ROOT / "config" / "config.yaml"
LABELS_PATH = ROOT / "data" / "labels.csv"
REPORT_PATH = ROOT / "outputs" / "reports" / "inspection_report.csv"

REPO_URL = "https://github.com/Coderplayer66/industrial-vision-qc"
PORTFOLIO_URL = "https://coderplayer66.github.io/hk-web3-portfolio/"
DD_AGENT_URL = "https://coderplayer66.github.io/due-diligence-agent/"

GALLERY_SAMPLES = [
    ("pass_000_none", "Washer · Normal", "PASS"),
    ("pass_001_none", "Metal Plate · Normal", "PASS"),
    ("pass_004_none", "PCB · Normal", "PASS"),
    ("fail_001_black_spot", "Metal Plate · Black Spots", "FAIL"),
    ("fail_003_edge_chip", "Washer · Edge Chip", "FAIL"),
    ("fail_004_edge_chip", "Metal Plate · Edge Chip", "FAIL"),
    ("fail_010_scratch", "Washer · Scratch", "FAIL"),
    ("fail_000_stain", "PCB · Stain (caught via scratch/spot)", "FAIL"),
]

PIPELINE_STEPS = [
    ("1. Preprocess", "Grayscale, 5x5 Gaussian blur, inverse binary threshold (220), Canny edges (50/150), and 5x5 morphology open/close."),
    ("2. Part Localization", "Largest external contour >= 10,000 px fills binary part mask and computes rotated minimum-area bounding box (minAreaRect)."),
    ("3. Measurement", "Converts rotated pixel dimensions and contour area into mm / mm^2 using calibrated scale (10.0 px/mm)."),
    ("4. Defect Detection", "Dark threshold (<70) + aspect-ratio filter for black spots, HoughLinesP + aspect ratio for scratches, and convex hull deficit (>=1.2%) for edge chips."),
    ("5. Decision & Export", "Evaluates L/W tolerance and cumulative defect limits from config.yaml; renders annotated PNGs and structured CSV quality reports."),
]


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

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

    step_cards = "".join(
        f"<div class='card'><h4>{html.escape(title)}</h4><p>{html.escape(desc)}</p></div>"
        for title, desc in PIPELINE_STEPS
    )

    cfg_rows = "".join(
        f"<tr><td><code>{html.escape(str(k))}</code></td><td><code>{html.escape(str(v))}</code></td></tr>"
        for k, v in config.items()
    )

    gallery_html = []
    for stem, caption, expected in GALLERY_SAMPLES:
        fname = f"{stem}.png"
        r = row_by_name.get(fname, {})
        verdict = r.get("result", expected)
        badge_cls = "pass" if verdict == "PASS" else "fail"
        dims = f"{r.get('length_mm', '-')} x {r.get('width_mm', '-')} mm"
        defects = r.get("defect_types", "none")
        reason = r.get("reason", "")
        gallery_html.append(
            f"""<div class="sample-card">
  <div class="sample-head">
    <strong>{html.escape(caption)}</strong>
    <span class="badge {badge_cls}">{html.escape(verdict)}</span>
  </div>
  <div class="pair">
    <figure><img src="assets/inputs/{html.escape(fname)}" alt="Input {html.escape(stem)}" loading="lazy" /><figcaption>Input: {html.escape(fname)}</figcaption></figure>
    <figure><img src="assets/outputs/{html.escape(stem)}_result.png" alt="Result {html.escape(stem)}" loading="lazy" /><figcaption>Output: {html.escape(defects)}</figcaption></figure>
  </div>
  <div class="sample-meta">Dimensions: <code>{html.escape(dims)}</code> · Reason: <code>{html.escape(reason)}</code></div>
</div>"""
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
            f"<td>{html.escape(r['length_mm'])} x {html.escape(r['width_mm'])}</td>"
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
<title>Industrial Vision QC — OpenCV Inspection Prototype</title>
<style>
  :root {{ --bg:#f8fafc; --card:#ffffff; --text:#1a202c; --muted:#4a5568; --navy:#0f172a; --accent:#0369a1; --border:#e2e8f0; --pass-bg:#dcfce7; --pass-fg:#166534; --fail-bg:#fee2e2; --fail-fg:#991b1b; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.55; }}
  header {{ background:linear-gradient(135deg,#0f172a,#0369a1); color:#fff; padding:2.4rem 1.4rem 2.1rem; }}
  .wrap {{ max-width:1120px; margin:0 auto; padding:0 1rem; }}
  h1 {{ margin:0 0 .4rem; font-size:1.95rem; }}
  .sub {{ opacity:.92; max-width:840px; }}
  .btn-row {{ display:flex; flex-wrap:wrap; gap:.6rem; margin-top:1.1rem; }}
  .btn {{ background:rgba(255,255,255,.16); color:#fff; text-decoration:none; padding:.45rem .9rem; border-radius:6px; font-weight:600; font-size:.9rem; }}
  .btn:hover {{ background:rgba(255,255,255,.28); }}
  main {{ padding:2rem 0 4rem; }}
  section {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:1.5rem; margin-bottom:1.5rem; box-shadow:0 1px 2px rgba(0,0,0,.04); }}
  h2 {{ margin-top:0; color:var(--navy); border-bottom:2px solid var(--border); padding-bottom:.45rem; font-size:1.3rem; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:1rem; margin-bottom:1rem; }}
  .kpi {{ background:#f1f5f9; padding:.95rem 1rem; border-radius:8px; border-left:4px solid var(--accent); }}
  .kpi .lbl {{ font-size:.76rem; color:var(--muted); text-transform:uppercase; font-weight:700; }}
  .kpi .val {{ font-size:1.4rem; font-weight:700; margin-top:.2rem; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:.9rem; }}
  .card {{ background:#f8fafc; border:1px solid var(--border); border-top:3px solid var(--accent); border-radius:8px; padding:.85rem 1rem; }}
  .card h4 {{ margin:0 0 .35rem; color:var(--navy); }}
  .card p {{ margin:0; font-size:.87rem; color:var(--muted); }}
  .gallery {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(440px,1fr)); gap:1rem; }}
  @media (max-width:520px) {{ .gallery {{ grid-template-columns:1fr; }} }}
  .sample-card {{ border:1px solid var(--border); border-radius:8px; padding:.85rem; background:#f8fafc; }}
  .sample-head {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:.6rem; }}
  .pair {{ display:grid; grid-template-columns:1fr 1fr; gap:.6rem; }}
  figure {{ margin:0; }}
  figure img {{ width:100%; height:auto; border-radius:5px; border:1px solid var(--border); display:block; }}
  figcaption {{ font-size:.78rem; color:var(--muted); margin-top:.25rem; }}
  .sample-meta {{ margin-top:.55rem; font-size:.8rem; color:var(--muted); }}
  .badge {{ display:inline-block; padding:.14rem .55rem; border-radius:999px; font-size:.75rem; font-weight:700; }}
  .badge.pass {{ background:var(--pass-bg); color:var(--pass-fg); }}
  .badge.fail {{ background:var(--fail-bg); color:var(--fail-fg); }}
  .note {{ background:#fffbeb; border-left:4px solid #d97706; padding:.8rem 1rem; border-radius:6px; font-size:.89rem; color:#78350f; margin:.9rem 0; }}
  .table-wrap {{ overflow-x:auto; margin-top:.8rem; }}
  table {{ width:100%; border-collapse:collapse; font-size:.84rem; }}
  th, td {{ border:1px solid var(--border); padding:.45rem .6rem; text-align:left; }}
  th {{ background:var(--navy); color:#fff; }}
  tr:nth-child(even) {{ background:#f8fafc; }}
  .reason {{ font-size:.78rem; color:var(--muted); }}
  .filter-bar {{ display:flex; gap:.5rem; margin:.6rem 0; }}
  .fbtn {{ border:1px solid var(--border); background:#f1f5f9; padding:.35rem .8rem; border-radius:6px; cursor:pointer; font-weight:600; }}
  .fbtn.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
  code {{ background:#e2e8f0; padding:.08rem .3rem; border-radius:4px; font-size:.83em; }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:.9rem; border-radius:6px; overflow-x:auto; font-size:.82rem; }}
  pre code {{ background:none; color:inherit; }}
  footer {{ text-align:center; color:var(--muted); font-size:.85rem; padding-bottom:2rem; }}
  footer a {{ color:var(--accent); }}
</style>
</head>
<body>
<header><div class="wrap">
  <h1>OpenCV Industrial Vision Inspection Prototype</h1>
  <div class="sub">PC-local smart manufacturing machine vision QC pipeline: synthetic part generation, contour localization, pixel-to-mm dimensional measurement, rule-based defect detection (black spots, scratches, edge chips), YAML PASS/FAIL gating, CSV audit reports, and Streamlit UI.</div>
  <div class="btn-row">
    <a class="btn" href="{REPO_URL}" target="_blank">GitHub Source</a>
    <a class="btn" href="#gallery">Visual Before/After Gallery</a>
    <a class="btn" href="#benchmark">24-Sample Benchmark</a>
    <a class="btn" href="{PORTFOLIO_URL}" target="_blank">Main Portfolio</a>
    <a class="btn" href="{DD_AGENT_URL}" target="_blank">Due Diligence Agent</a>
  </div>
</div></header>

<main class="wrap">
  <section>
    <h2>1. Pipeline Architecture &amp; Inspection Rules</h2>
    <div class="kpis">
      <div class="kpi"><div class="lbl">Test Batch Size</div><div class="val">{total} Images</div></div>
      <div class="kpi"><div class="lbl">Binary PASS/FAIL Accuracy</div><div class="val">{tp + tn}/{total} ({acc_pct:.0f}%)</div></div>
      <div class="kpi"><div class="lbl">Confusion Matrix</div><div class="val">TP={tp} · TN={tn} · FP={fp} · FN={fn}</div></div>
      <div class="kpi"><div class="lbl">Camera Scale (YAML)</div><div class="val">{html.escape(str(config.get("pixel_per_mm", 10.0)))} px/mm</div></div>
    </div>
    <div class="grid">{step_cards}</div>
    <details style="margin-top:1rem">
      <summary style="cursor:pointer;font-weight:700;color:var(--navy)">Inspect <code>config/config.yaml</code> Decision Thresholds</summary>
      <div class="table-wrap"><table><thead><tr><th>Parameter</th><th>Value</th></tr></thead><tbody>{cfg_rows}</tbody></table></div>
    </details>
  </section>

  <section id="gallery">
    <h2>2. Visual Defect Detection Gallery (Input vs. Annotated Output)</h2>
    <p style="color:var(--muted);margin-top:0">Curated pairs across all 3 synthetic part families (Washer, Metal Plate, PCB) and all 4 failure modes.</p>
    <div class="gallery">{''.join(gallery_html)}</div>
  </section>

  <section id="benchmark">
    <h2>3. 24-Sample Evaluation &amp; Honest Error Analysis</h2>
    <div class="note">
      <strong>Engineering Scope &amp; Limitations:</strong>
      <ul style="margin:.35rem 0 0 1.2rem;padding:0">
        <li><strong>Synthetic fixed-distance calibration:</strong> All 24/24 binary decisions match <code>data/labels.csv</code> on <code>640x480</code> Gaussian-noisy renders with uniform background and fixed <code>10.0 px/mm</code> scale; real factory deployment requires checkerboard perspective calibration and uneven-illumination normalization.</li>
        <li><strong>Subtype overlap on irregular stains/scratches:</strong> Dark PCB stains (<code>fail_000_stain</code>) and scratches crossing inner holes (<code>fail_010_scratch</code>) trigger <code>FAIL</code> reliably, but activate overlapping <code>black_spot</code> + <code>scratch</code> tags under fixed dark thresholding (<code>70</code>) and <code>HoughLinesP</code>.</li>
        <li><strong>Inner-hole masking boundary:</strong> <code>locate_part</code> fills the largest <code>RETR_EXTERNAL</code> contour to build <code>part_mask</code>, so inner-hole inspection in <code>detect_holes</code> is currently a structural stub unless switched to <code>RETR_CCOMP</code> hierarchy masking.</li>
      </ul>
    </div>
    <div class="filter-bar">
      <button class="fbtn active" onclick="filterRows('ALL', this)">All ({total})</button>
      <button class="fbtn" onclick="filterRows('PASS', this)">PASS ({tn})</button>
      <button class="fbtn" onclick="filterRows('FAIL', this)">FAIL ({tp})</button>
    </div>
    <div class="table-wrap">
      <table id="reportTable">
        <thead><tr><th>Image</th><th>Truth</th><th>Pred</th><th>L x W (mm)</th><th>Area (mm^2)</th><th>Defects</th><th>Detected Types</th><th>Decision Reason</th></tr></thead>
        <tbody>{''.join(table_rows)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>4. Run Locally (Batch CLI, Streamlit UI &amp; Unit Tests)</h2>
<pre><code>pip install -r requirements.txt
python -m src.synthetic_data                 # generate 48 synthetic images + test split
python -m src.main                           # batch-inspect data/test &amp; write CSV report
streamlit run app.py                         # interactive upload + mask inspection UI
python -m unittest discover -s tests -v      # run automated unit tests</code></pre>
  </section>
</main>
<footer><a href="{PORTFOLIO_URL}">Main Portfolio</a> · <a href="{REPO_URL}">GitHub Repo</a></footer>
<script>
function filterRows(status, btn) {{
  document.querySelectorAll('.fbtn').forEach(b => b.classList.remove('active'));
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
    print("Built site at:", DOCS / "index.html")


if __name__ == "__main__":
    main()
