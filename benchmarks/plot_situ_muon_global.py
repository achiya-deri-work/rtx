"""Show held-out scores for three ways to scale the same Muon algorithm."""

import argparse
import csv
from pathlib import Path

from .plot_situ_bound_directions import ROOT, write_chart

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · Muon step size and allocation</title>
<style>STYLE_HERE</style>
<header>RTX &nbsp; / &nbsp; E32 TRAINING STUDIES</header>
<h1>Does each expert need its own scale?</h1>
<p>Both alternatives target an overall RMS of 0.2 before the learning rate. The shared rule preserves relative step sizes across all 576 routed matrices. The independent rule gives every gate, up and down matrix the same RMS.</p>
<nav>
<label>Tokens per update<select id="tokens"><option>8192</option><option>4096</option></select></label>
<label>Seed<select id="seed"><option value="">Three-seed mean</option><option>731</option><option>732</option><option>733</option></select></label>
<label>Evaluation<select id="view"><option value="native">Native</option><option value="common">Common BF16</option></select></label>
<label>Metric<select id="metric"><option value="loss">Loss</option><option value="accuracy_pct">Accuracy</option></select></label>
</nav>
<article><h2 id="heading"></h2><p id="hint"></p>
<div class="wrap"><table id="results"></table></div>
<p>The late mean averages steps 800, 900 and 1,000. Compare within a token count. Larger pools consume more data per step.</p></article>
<article><h2>What changes at equal total step size?</h2>
<p>Per-matrix minus shared. &nbsp; <b style="color:#2057bf">● NVFP4</b> &nbsp; <b style="color:#a8470b">● MXFP8</b></p>
<div class="wrap" id="policy"></div>
<h2>How does expert precision affect validation?</h2>
<p>NVFP4 minus MXFP8. &nbsp; <b style="color:#586a74">● Shape</b> &nbsp; <b style="color:#854589">● Shared</b> &nbsp; <b style="color:#007463">● Per matrix</b></p>
<div class="wrap" id="gap"></div>
<div class="wrap"><table id="comparison"></table></div></article>
<p><a href="README.md">Study notes</a> · <a href="scores.csv">Scores</a> · <a href="summary.csv">Paired changes</a> · <a href="probes.csv">Measured step sizes</a></p>
<script>
const data=DATA_HERE,get=id=>document.getElementById(id),steps=Array.from({length:10},(_,i)=>100*(i+1));
PLOT_HERE
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const diff=(a,b)=>a.map((v,i)=>v-b[i]);
function render(){
 const loss=get('metric').value==='loss',seed=get('seed').value,view=get('view').value;
 const rows=data.filter(r=>r.tokens===get('tokens').value&&r.view===view&&(!seed||r.seed===seed));
 const curves=['nv_shape','nv_global','nv_exact','mx_shape','mx_global','mx_exact'].map(k=>steps.map(s=>mean(rows.filter(r=>r.path===k&&+r.step===s).map(r=>+r[get('metric').value]))));
 const [n,g,e,m,h,f]=curves,digits=loss?5:3,fmt=v=>v.toFixed(digits);
 get('heading').textContent=(loss?'Loss in nats per byte':'Accuracy (%)')+' · '+get('tokens').value+' tokens';
 get('hint').textContent=loss?'Lower is better. A negative change is an improvement.':'Higher is better. Changes are in percentage points.';
 const scores=(id,labels,series)=>table(id,[['Comparison','Step 100','Step 500','Late mean','Step 1,000'],...series.map((y,i)=>[labels[i],fmt(y[0]),fmt(y[4]),fmt(mean(y.slice(-3))),fmt(y[9])])]);
 scores('results',['NVFP4 · shape','NVFP4 · shared','NVFP4 · per matrix','MXFP8 · shape','MXFP8 · shared','MXFP8 · per matrix'],curves);
 const changes=[diff(e,g),diff(f,h),diff(n,m),diff(g,h),diff(e,f)];
 plot('policy',[[changes[0],'#2057bf'],[changes[1],'#a8470b']],digits-1,true);
 plot('gap',[[changes[2],'#586a74'],[changes[3],'#854589'],[changes[4],'#007463']],digits-1,true);
 scores('comparison',['Per matrix − shared · NVFP4','Per matrix − shared · MXFP8','Gap · shape','Gap · shared','Gap · per matrix'],changes);
}
for(const id of ['tokens','seed','view','metric'])get(id).onchange=render;
render();
</script></html>
"""


def render(root):
    with (root / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 720
    write_chart(root, PAGE, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, nargs="?", default=ROOT / "muon" / "rms" / "global"
    )
    render(p.parse_args().root)
