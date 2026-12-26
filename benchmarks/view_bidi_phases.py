"""Render the verified E32 and E128 phase summaries as four offline tables."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path


def render(folder):
    with (folder / "summary.csv").open() as f:
        data = list(csv.DictReader(f))
    for board in ("0", "1"):
        for model in ("E32", "E128"):
            for phase in ("forward", "backward"):
                rows = [
                    r
                    for r in data
                    if (r["GPU"], r["model"], r["phase"]) == (board, model, phase)
                ]
                assert rows[-1]["operation"] == "total"
                for key in ("mx_ms", "nv_ms", "mx_pct", "nv_pct"):
                    assert isclose(
                        sum(float(r[key]) for r in rows[:-1]), float(rows[-1][key])
                    )
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    (folder / "index.html").write_text(PAGE.replace("__DATA__", payload))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>E32 and E128 training profiles</title>
<style>
*{box-sizing:border-box}body{max-width:1500px;margin:0 auto;padding:2.4vw;background:#f4f6f7;color:#192a3c;font:15px/1.45 system-ui}
h1{margin:0;font-size:clamp(24px,3vw,38px);letter-spacing:-.04em}p{max-width:95ch}
header,nav,h2{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px}
button,select{font:inherit;background:white;border:1px solid #b4c2cd;padding:7px;border-radius:6px;color:inherit}
nav{justify-content:flex-start;margin:16px 0}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,570px),1fr));gap:18px}
section{min-width:0;overflow:auto;border:1px solid #dbe2e7;border-radius:10px;background:white;padding:15px}
h2{margin:0;font-size:19px}strong{color:#086657}small{color:#4a5b6e;font-size:13px}
table{border-collapse:collapse;width:100%;font:14px/1.5 system-ui;font-variant-numeric:tabular-nums;white-space:nowrap;margin-top:12px}
td,th{text-align:right;padding:5px;border-bottom:1px solid #e4e8ec}th:first-child,td:first-child{text-align:left}
tfoot,thead{background:#edf2f6;font-weight:650}td.bar{background:linear-gradient(to right,var(--color) var(--w),transparent var(--w))}
a{color:#064e92}.slow{color:#9a3918}label{display:flex;align-items:center;gap:8px}
@media print{body{padding:0}section{break-inside:avoid}table{font-size:11px}nav{display:none}}
</style>
<header><h1>Where training time goes</h1><span>RTX 5090 · bidirectional · seed 741</span></header>
<p>Each percentage is a share of one forward or backward pass. Speedup divides MXFP8 time by NVFP4 time. Savings show the difference in microseconds. Positive values favor NVFP4.</p>
<nav><label>Trace <select id="board"><option value="0">GPU 0 · AdamW</option><option value="1">GPU 1 · Muon + AdamW</option></select></label>
<label>Sort by <select id="sort"><option value="nv_ms">NVFP4 time</option><option value="mx_ms">MXFP8 time</option><option value="saved">Time saved</option><option value="order">Execution order</option></select></label></nav>
<main></main>
<p>Means over steps 13–24. Simultaneous kernels split busy time equally. Gaps include profiler effects. Totals exclude clipping, optimizer work and weight publication. Both models use BF16 attention and top-four routing with 1,024 assignments per expert. These traces precede the E32 residual fusion experiment.</p>
<a href="README.md">Method</a> · <a href="summary.csv">Phase means</a> · <a href="phases.csv">Per-update data</a>
<script>
const data=__DATA__, board=document.querySelector('#board'), sort=document.querySelector('#sort');
function draw(){
const main=document.querySelector('main');main.replaceChildren();
for(const model of ['E32','E128'])for(const phase of ['forward','backward']){
const rows=data.filter(r=>r.GPU===board.value&&r.model===model&&r.phase===phase);
const total=rows.pop(), saved=r=>1000*(r.mx_ms-r.nv_ms);
const value=r=>sort.value==='saved'?saved(r):Number(r[sort.value]);
if(sort.value!=='order')rows.sort((a,b)=>value(b)-value(a));
const section=document.createElement('section');
section.innerHTML='<h2>'+model+' '+phase+'<strong>'+Number(total.speed).toFixed(3)+'×</strong></h2><small>'+
(model==='E32'?'6 layers · D512 · 16 × 512 tokens':'4 layers · D768 · 64 × 512 tokens')+
'</small><table><thead><tr><th>Operation</th><th>MX ms</th><th>Share</th><th>NV ms</th><th>Share</th><th>Saved µs</th><th>Speed</th></tr></thead><tbody></tbody><tfoot></tfoot></table>';
for(const r of [...rows,total]){
const tr=section.querySelector(r===total?'tfoot':'tbody').insertRow();
tr.insertCell().textContent=r===total?'Total':r.operation;
for(const p of ['mx','nv']){
tr.insertCell().textContent=Number(r[p+'_ms']).toFixed(3);
const cell=tr.insertCell(), pct=Number(r[p+'_pct']);cell.textContent=pct.toFixed(1)+'%';
if(r!==total){cell.className='bar';cell.style.setProperty('--color',p==='mx'?'#dce7fc':'#c1eee3');cell.style.setProperty('--w',pct+'%')}}
const delta=tr.insertCell();delta.textContent=saved(r).toFixed(1);if(saved(r)<0)delta.className='slow';
tr.insertCell().textContent=Number(r.speed).toFixed(2)+'×'}
main.append(section)}}
board.onchange=draw;sort.onchange=draw;draw()
</script></html>
"""

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    render(p.parse_args().folder)
