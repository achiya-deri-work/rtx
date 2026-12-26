"""Render an offline view of matched update times and validation endpoints."""

from html import escape


def delta(value, digits):
    if value is None:
        return "—"
    color = "better" if value < 0 else "worse" if value > 0 else ""
    return f'<span class="{color}">{value:+.{digits}f}</span>'


def endpoint(r, which):
    if which == "clock" and not r.get("within_budget", True):
        return '<span class="clock">Outside budget</span>'
    key = f"equal_{which}_nv_delta_"
    loss = delta(r[key + "loss"], 5)
    error = delta(r[key + "error_pp"], 3)
    return f'<span class="{which}">{loss} &nbsp; / &nbsp; {error}</span>'


def line(r, seed=False):
    speed = r["wall_ms_speed"]
    passed = r["groups_passed"]
    n = 4 if seed else 12
    low = r["wall_ms_min"] if seed else r["wall_min"]
    if seed:
        label = str(r["seed"])
        count = r["nv_steps"] if r["within_budget"] else "—"
        extra = f'<span class="data">1,500</span><span class="clock">{count}</span>'
        title = f"MXFP8 {r['mx_seconds']:.3f}s · NVFP4 {r['nv_equal_data_seconds']:.3f}s / {r['nv_equal_clock_seconds']:.3f}s"
    else:
        label = f"{r['model']} · {('AdamW' if r['optimizer'] == 'adamw' else 'Muon + AdamW')}"
        extra = f'<span class="data">1,500</span><span class="clock">{r["clock_matches"]}/3 matched</span>'
        title = "Expand to see each seed"
    return f"""<div class="row" title="{escape(title)}"><b>{escape(label)}</b>
    <span class="speed" style="--score:{max(0, min(100, (speed - 1) * 200)):.2f}%">{speed:.3f}×</span>
    <span class="{"worse" if passed < n else ""}">{low:.3f}× · {passed}/{n}</span>
    <span>{r["mx_ktps"]:.0f} → {r["nv_ktps"]:.0f}</span>
    <span>{r["mx_mib"]:.0f} → {r["nv_mib"]:.0f}</span>
    <span>{extra}</span><span>{endpoint(r, "data")}{endpoint(r, "clock")}</span></div>"""


def render(summary, rows):
    sections = []
    for r in summary:
        records = [
            x
            for x in rows
            if (x["model"], x["optimizer"]) == (r["model"], r["optimizer"])
        ]
        detail = "".join(line(x, True) for x in records)
        phases = " · ".join(
            f"{name} {r[k + '_ratio']:.3f}×"
            for k, name in (("f", "Forward"), ("b", "Backward"), ("opt", "Optimizer"))
        )
        targets = records[0]["targets"]
        sections.append(f"""<details><summary>{line(r)}</summary>
        <p>{phases} &nbsp; | &nbsp; {targets:,} masked validation bytes</p>{detail}</details>""")
    return HEAD + "".join(sections) + FOOT


HEAD = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RTX · Tuned encoder training</title>
<style>
body{margin:4vw auto;max-width:1200px;padding:0 18px;background:#101823;color:#e5edf4;font:15px/1.5 system-ui}
h1{font-size:clamp(24px,4vw,36px);margin:.3em 0}p,header,footer{color:#adbece}header{letter-spacing:.11em}
input{accent-color:#52d3ce}label{cursor:pointer;margin-right:1.5rem}main{overflow-x:auto;margin:20px 0}
.row{display:grid;grid-template-columns:1.5fr 1fr 1fr 1fr 1.1fr 1fr 1.5fr;text-align:right;gap:.6em;
min-width:1010px;padding:14px;font-variant-numeric:tabular-nums;align-items:center;font-size:14px}
.row b{text-align:left}summary{cursor:pointer;list-style:none;background:#1b2b40}
summary b:before{content:"＋ ";color:#65e3dd}details[open] summary b:before{content:"− "}
details{margin-bottom:6px}details[open]{background:#152233}details p{padding-left:14px;font-size:13px}
details>.row{border-top:1px solid #293b52}summary:hover{background:#223853}
#clock:checked~main .data,#data:checked~main .clock{display:none}
.speed{position:relative;padding-bottom:3px;background:linear-gradient(to right,#49c3c3 var(--score),#4c6174 0) bottom/100% 3px no-repeat}
.speed:after{position:absolute;left:50%;height:9px;bottom:-3px;content:"";border-left:1px solid white}
.better,a{color:#63dfc1}.worse{color:#ffae90}footer{font-size:14px}
</style>
<header>RTX 5090 &nbsp; / &nbsp; BIDIRECTIONAL ENCODERS</header>
<h1>MXFP8 → NVFP4 training</h1>
<p>Expand a row for all three seeds. Switch budgets to compare validation on the same data or at the same training time.</p>
<input id="data" type="radio" name="budget"><label for="data">Equal updates</label>
<input id="clock" type="radio" name="budget" checked><label for="clock">Equal training time</label>
<main><div class="row"><b>Model · Optimizer</b><span>Full step</span><span>Min · ≥1.25×</span>
<span>k tokens/s</span><span>Resident MiB</span><span>NV updates</span><span>Δ loss / Δ error (pp)</span></div>
"""
FOOT = """</main><footer>
Speed bars run from 1× to 1.5× with a mark at 1.25×. Speed and memory use seed medians.
Validation changes are means of paired NVFP4 minus MXFP8 differences. Negative favors NVFP4.
Hover on a seed for elapsed seconds. Training excludes setup, warmup and validation.
<p>D512 and D1024 use 8,192 tokens per update and E128 uses 32,768. AdamW ran on GPU 0 and Muon plus AdamW on GPU 1.
Dense seed 741 continued from a checkpoint in a fresh process.</p>
<a href="README.md">Protocol</a> · <a href="seeds.csv">Seeds</a> · <a href="updates.csv">Timings</a>
</footer></html>
"""
