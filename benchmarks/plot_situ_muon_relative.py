"""Offline equal-energy and rate comparisons for the E32 expert study."""

import argparse
import csv
from pathlib import Path

from .plot_situ_bound_directions import ROOT, write_chart

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · Expert step allocation</title><style>STYLE_HERE</style>
<header>RTX &nbsp; / &nbsp; E32 TRAINING STUDIES</header>
<h1>How much of the update should go to down?</h1>
<p>Muon normalizes each routed matrix to RMS 0.2. The four settings change the LR applied afterward.
The two matched pairs spend the same total squared update per pair.</p>
<nav>
<label>Tokens per update<select id="tokens"><option>8192</option><option>4096</option></select></label>
<label>Seed<select id="seed"><option value="">Three-seed mean</option><option>731</option><option>732</option><option>733</option></select></label>
<label>Evaluation<select id="view"><option value="native">Native</option><option value="common">Common BF16</option></select></label>
<label>Metric<select id="metric"><option value="loss">Loss</option><option value="accuracy_pct">Accuracy</option></select></label>
<label>Comparison<select id="pair">
<option value="relative,exact">Relative vs exact</option>
<option value="down,reduced">Down only vs reduced</option>
<option value="down,exact">Down only vs exact</option>
<option value="reduced,exact">Reduced vs exact</option>
<option value="down,relative">Down only vs relative</option>
</select></label></nav>
<article><h2 id="heading"></h2><p id="hint"></p>
<div class="wrap"><table id="results"></table></div>
<p>Late scores average updates 800, 900 and 1,000. Gaps are NVFP4 minus MXFP8.</p>
<h2 id="change"></h2>
<p><b style="color:#2057bf">● NVFP4</b> &nbsp; <b style="color:#a8470b">● MXFP8</b></p>
<div class="wrap" id="policy"></div>
<h2>Precision gap over training</h2><p id="labels"></p>
<div class="wrap" id="gap"></div>
<div class="wrap"><table id="comparison"></table></div></article>
<p>Only routed experts change training precision. All other parameters use AdamW.
Each batch size has its own training and validation pool.</p>
<p><a href="README.md">Study notes</a> · <a href="scores.csv">Scores</a> · <a href="summary.csv">Paired changes</a> · <a href="steps.csv">Measured steps</a></p>
<script>
const data=DATA_HERE,get=id=>document.getElementById(id),steps=Array.from({length:10},(_,i)=>100*(i+1));
PLOT_HERE
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const diff=(a,b)=>a.map((v,i)=>v-b[i]);
const names={exact:'Exact',relative:'Relative',reduced:'Reduced',down:'Down only'};
const rates={exact:'1 / 1',relative:'1.2 / 0.3464',reduced:'0.8333 / 0.8333',down:'1 / 0.2887'};
function render(){
 const metric=get('metric').value,loss=metric==='loss',seed=get('seed').value,view=get('view').value;
 const rows=data.filter(r=>r.tokens===get('tokens').value&&r.view===view&&(!seed||r.seed===seed));
 const [a,b]=get('pair').value.split(','),digits=loss?5:3,fmt=v=>v.toFixed(digits);
 const curve=k=>steps.map(s=>mean(rows.filter(r=>r.path===k&&+r.step===s).map(r=>+r[metric])));
 const score=k=>[fmt(mean(k.slice(-3))),fmt(k[9])];
 const values=k=>{const nv=curve('nv_'+k),mx=curve('mx_'+k);return [nv,mx,diff(nv,mx)]};
 const v=values(a),u=values(b);
 get('heading').textContent=(loss?'Loss in nats per byte':'Accuracy (%)')+' · '+get('tokens').value+' tokens';
 get('hint').textContent='LR factors are gate and up / down. '+(loss?'Lower is better.':'Higher is better. Changes use percentage points.');
 table('results',[['Rule','LR factors','NV late','NV end','MX late','MX end','Gap late','Gap end'],
 ...Object.keys(names).map(k=>[names[k],rates[k],...values(k).flatMap(score)])]);
 get('change').textContent=names[a]+' minus '+names[b];
 get('labels').innerHTML='<b style="color:#007463">● '+names[a]+'</b> &nbsp; <b style="color:#586a74">● '+names[b]+'</b>';
 const changes=[diff(v[0],u[0]),diff(v[1],u[1]),diff(v[2],u[2])];
 plot('policy',[[changes[0],'#2057bf'],[changes[1],'#a8470b']],digits-1,true);
 plot('gap',[[v[2],'#007463'],[u[2],'#586a74']],digits-1,true);
 table('comparison',[['Change','Step 100','Step 500','Late mean','Step 1,000'],
 ...changes.map((y,i)=>[['NVFP4','MXFP8','Precision gap'][i],fmt(y[0]),fmt(y[4]),...score(y)])]);
}
for(const id of ['tokens','seed','view','metric','pair'])get(id).onchange=render;
render();
</script></html>
"""


def render(root):
    with (root / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 960
    write_chart(root, PAGE, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, nargs="?", default=ROOT / "muon" / "rms" / "relative"
    )
    render(p.parse_args().root)
