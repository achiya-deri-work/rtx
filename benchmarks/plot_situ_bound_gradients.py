"""Plot conditional forward changes and isolated E32 derivative changes."""

import argparse
import csv
from pathlib import Path

from .plot_situ_bound_directions import ROOT, write_chart

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · E32 gradient selection</title>
<style>STYLE_HERE</style>
<header>RTX &nbsp; / &nbsp; TRAINING STUDIES</header>
<h1>When does higher precision help the routed experts?</h1>
<p>Each line shows the change from switching one calculation to MXFP8. Routed experts use Muon. Attention projections and shared SiTU stay in MXFP8 throughout training.</p>
<nav>
<label>Tokens per update<select id="tokens"><option>8192</option><option>4096</option></select></label>
<label>Initialization and order<select id="seed"><option value="">Three-seed mean</option><option>731</option><option>732</option><option>733</option></select></label>
<label>Evaluation<select id="view"><option value="native">Native</option><option value="common">Common BF16</option></select></label>
<label>Metric<select id="metric"><option value="loss">Loss</option><option value="accuracy_pct">Accuracy</option></select></label>
</nav>
<article><h2 id="heading"></h2>
<p id="hint"></p>
<h2>Switch forward to MXFP8</h2>
<p>Compare the same intervention with each backward recipe held fixed.</p>
<p id="opposite"></p><div class="wrap" id="forward"></div>
<h2>Switch selected gradients to MXFP8</h2>
<p>Forward stays in NVFP4. Each comparison starts from an entirely NVFP4 routed expert.</p>
<p id="derivatives"></p><div class="wrap" id="backward"></div>
<div class="wrap"><table id="results"></table></div>
<p><small>The late mean covers steps 800, 900 and 1,000. Each checkpoint uses the same 16 held-out batches within a pool. Hover over a point to read its value.</small></p></article>
<p><a href="README.md">Study notes</a> · <a href="protocol.md">Protocol</a> · <a href="pairs.csv">Paired values</a> · <a href="../directions/index.html">Four precision paths</a></p>
<script>
const data=DATA_HERE,get=id=>document.getElementById(id),steps=Array.from({length:10},(_,i)=>(i+1)*100);
PLOT_HERE
const avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
const colors=['#2057bf','#a8470b','#007463','#694daf'];
function render(){
 const loss=get('metric').value==='loss',seed=get('seed').value,view=get('view').value;
 const rows=data.filter(r=>r.tokens===get('tokens').value&&r.view===view&&(!seed||r.seed===seed));
 const curve=k=>steps.map(s=>avg(rows.filter(r=>r.path===k&&+r.step===s).map(r=>+r[get('metric').value])));
 const diff=(k,ref)=>{const b=curve(ref);return curve(k).map((v,i)=>v-b[i])};
 const digits=loss?5:3,fmt=v=>v.toFixed(digits);
 get('heading').textContent=(loss?'Loss change in nats per byte':'Accuracy change in percentage points')+' · '+get('tokens').value+' tokens';
 get('hint').textContent=loss?'Below zero is better.':'Above zero is better.';
 const summary=[['Switch to MXFP8','Step 600','Late mean','Step 1,000']];
 function panel(id,legend,names,series){
  get(legend).innerHTML=names.map((s,i)=>'<b style="color:'+colors[i]+'">● '+s+'</b>').join(' &nbsp; ');
  plot(id,series.map((v,i)=>[v,colors[i]]),digits-1,true);
  series.forEach((v,i)=>summary.push([names[i],fmt(v[5]),fmt(avg(v.slice(-3))),fmt(v[9])]));
 }
 panel('forward','opposite',['Forward with MXFP8 backward','Forward with NVFP4 backward'],[diff('mx_mx','all'),diff('mx_nv','none')]);
 panel('backward','derivatives',['Expert weights','Expert inputs','Route probabilities','All gradients'],['weight','input','route','all'].map(k=>diff(k,'none')));
 table('results',summary);
}
for(const id of ['tokens','seed','view','metric'])get(id).onchange=render;
render();
</script></html>
"""


def render(root):
    with (root / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root.parent / "directions/scores.csv").open() as f:
        crossed = list(csv.DictReader(f))
    for key, other in (("none", "nv_nv"), ("all", "nv_mx")):
        assert [r for r in rows if r["path"] == key] == [
            {**r, "path": key} for r in crossed if r["path"] == other
        ]
    rows.extend(r for r in crossed if r["path"] in ("mx_mx", "mx_nv"))
    assert len(rows) == 840
    write_chart(root, PAGE, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT / "muon" / "gradients")
    render(p.parse_args().root)
