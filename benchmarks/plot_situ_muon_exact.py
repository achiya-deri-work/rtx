"""Interactive held-out scores for the two expert Muon update rules."""

import argparse
import csv
from pathlib import Path

from .plot_situ_bound_directions import ROOT, write_chart

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · Expert Muon RMS</title>
<style>STYLE_HERE</style>
<header>RTX &nbsp; / &nbsp; E32 TRAINING STUDIES</header>
<h1>Expert Muon with a fixed update RMS</h1>
<p>Compare the shape multiplier with explicit normalization to 0.2 before the learning rate. Each gate, up and down matrix gets its own normalization. The rest of the decoder uses AdamW throughout.</p>
<nav>
<label>Tokens per update<select id="tokens"><option>8192</option><option>4096</option></select></label>
<label>Seed<select id="seed"><option value="">Three-seed mean</option><option>731</option><option>732</option><option>733</option></select></label>
<label>Evaluation<select id="view"><option value="native">Native</option><option value="common">Common BF16</option></select></label>
<label>Metric<select id="metric"><option value="loss">Loss</option><option value="accuracy_pct">Accuracy</option></select></label>
</nav>
<article><h2 id="heading"></h2><p id="hint"></p>
<div class="wrap"><table id="results"></table></div>
<h2>Change from switching to explicit normalization</h2>
<p><b style="color:#2057bf">● NVFP4</b> &nbsp; <b style="color:#a8470b">● MXFP8</b></p>
<div class="wrap" id="policy"></div>
<h2>Precision gap under each rule</h2>
<p>NVFP4 minus MXFP8. Each point compares the same examples and initialization.</p>
<p><b style="color:#586a74">● Shape multiplier</b> &nbsp; <b style="color:#007463">● Explicit RMS</b></p>
<div class="wrap" id="gap"></div>
<div class="wrap"><table id="comparison"></table></div></article>
<p>The late window averages steps 800, 900 and 1,000. Each validation uses the same 16 held-out batches within a pool. Different pools consume different amounts of data.</p>
<p><a href="README.md">Study notes</a> · <a href="scores.csv">Scores</a> · <a href="summary.csv">Paired changes</a> · <a href="../README.md">Measured update sizes</a></p>
<script>
const data=DATA_HERE,get=id=>document.getElementById(id),steps=Array.from({length:10},(_,i)=>100*(i+1));
PLOT_HERE
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const diff=(a,b)=>a.map((v,i)=>v-b[i]);
function render(){
 const loss=get('metric').value==='loss',seed=get('seed').value,view=get('view').value;
 const rows=data.filter(r=>r.tokens===get('tokens').value&&r.view===view&&(!seed||r.seed===seed));
 const curves=['nv_shape','nv_exact','mx_shape','mx_exact'].map(k=>steps.map(s=>mean(rows.filter(r=>r.path===k&&+r.step===s).map(r=>+r[get('metric').value]))));
 const [n,e,m,f]=curves,digits=loss?5:3,fmt=v=>v.toFixed(digits);
 get('heading').textContent=(loss?'Loss in nats per byte':'Accuracy (%)')+' · '+get('tokens').value+' tokens';
 get('hint').textContent=loss?'Lower is better. A negative change is an improvement.':'Higher is better. Changes are in percentage points.';
 const scores=(id,labels,series)=>table(id,[['Comparison','Step 100','Step 500','Late mean','Step 1,000'],...series.map((y,i)=>[labels[i],fmt(y[0]),fmt(y[4]),fmt(mean(y.slice(-3))),fmt(y[9])])]);
 scores('results',['NVFP4 · shape','NVFP4 · exact','MXFP8 · shape','MXFP8 · exact'],curves);
 const changes=[diff(e,n),diff(f,m),diff(n,m),diff(e,f)];
 plot('policy',[[changes[0],'#2057bf'],[changes[1],'#a8470b']],digits-1,true);
 plot('gap',[[changes[2],'#586a74'],[changes[3],'#007463']],digits-1,true);
 scores('comparison',['Change · NVFP4','Change · MXFP8','Gap · shape','Gap · exact'],changes);
}
for(const id of ['tokens','seed','view','metric'])get(id).onchange=render;
render();
</script></html>
"""


def render(root):
    with (root / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 480
    write_chart(root, PAGE, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, nargs="?", default=ROOT / "muon" / "rms" / "exact"
    )
    render(p.parse_args().root)
