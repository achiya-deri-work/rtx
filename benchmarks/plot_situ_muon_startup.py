"""Plot first-step Muon measurements and the follow-up validation history."""

import argparse
import csv
from pathlib import Path

from .plot_situ_bound_directions import ROOT, write_chart

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · Muon on update one</title><style>STYLE_HERE</style>
<header>RTX &nbsp; / &nbsp; E32 TRAINING STUDIES</header>
<h1>Changing the first Muon update</h1>
<p>Both schedules use five Newton–Schulz iterations from update two onward.
The trial uses three on update one. Only routed matrices use Muon. Each has an independent target RMS of 0.2.</p>
<nav>
<label>Tokens per update<select id="tokens"><option>8192</option><option>4096</option></select></label>
<label>Seed<select id="seed"><option value="">Three-seed mean</option><option>731</option><option>732</option><option>733</option></select></label>
<label>Evaluation<select id="view"><option value="native">Native</option><option value="common">Common BF16</option></select></label>
<label>Metric<select id="metric"><option value="loss">Loss</option><option value="accuracy_pct">Accuracy</option></select></label>
</nav>
<article><h2 id="heading"></h2><p id="hint"></p>
<div class="wrap"><table id="results"></table></div>
<p>Late scores average updates 800, 900 and 1,000. Charts start at step 100.
Seed 731 informed the choice of three iterations.</p>
<h2>Three first minus five throughout</h2>
<p><b style="color:#2057bf">● NVFP4</b> &nbsp; <b style="color:#a8470b">● MXFP8</b></p>
<div class="wrap" id="policy"></div>
<h2>NVFP4 minus MXFP8</h2>
<p><b style="color:#586a74">● Five throughout</b> &nbsp; <b style="color:#007463">● Three first</b></p>
<div class="wrap" id="gap"></div>
<div class="wrap"><table id="comparison"></table></div></article>
<p><a href="README.md">Study notes</a> · <a href="scores.csv">Checkpoints</a> · <a href="summary.csv">Paired changes</a> · <a href="updates.csv">Actual updates</a> · <a href="../alignment/README.md">Direction study</a></p>
<script>
const data=DATA_HERE,get=id=>document.getElementById(id),steps=Array.from({length:10},(_,i)=>100*(i+1));
PLOT_HERE
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const diff=(a,b)=>a.map((v,i)=>v-b[i]);
function render(){
 const metric=get('metric').value,seed=get('seed').value,view=get('view').value,loss=metric==='loss';
 const rows=data.filter(r=>r.tokens===get('tokens').value&&r.view===view&&(!seed||r.seed===seed));
 const series=['nv_five','nv_startup','mx_five','mx_startup'].map(k=>[1,10,...steps].map(s=>mean(rows.filter(r=>r.path===k&&+r.step===s).map(r=>+r[metric]))));
 const [a,b,c,d]=series,digits=loss?5:3,fmt=v=>v.toFixed(digits);
 get('heading').textContent=(loss?'Loss in nats per byte':'Accuracy (%)')+' · '+get('tokens').value+' tokens';
 get('hint').textContent=loss?'Negative changes favor three iterations at startup.':'Positive changes favor three iterations at startup. Differences use percentage points.';
 function scores(id,labels,curves){
   table(id,[['Schedule or comparison','Step 1','Step 10','Step 100','Late mean','Step 1,000'],
     ...curves.map((v,i)=>[labels[i],...[...v.slice(0,3),mean(v.slice(-3)),v[11]].map(fmt)])]);
 }
 scores('results',['NVFP4 · five throughout','NVFP4 · three first','MXFP8 · five throughout','MXFP8 · three first'],series);
 const v=[diff(b,a),diff(d,c),diff(a,c),diff(b,d)];
 plot('policy',[[v[0].slice(2),'#2057bf'],[v[1].slice(2),'#a8470b']],digits-1,true);
 plot('gap',[[v[2].slice(2),'#586a74'],[v[3].slice(2),'#007463']],digits-1,true);
 scores('comparison',['Change · NVFP4','Change · MXFP8','Gap · five throughout','Gap · three first'],v);
}
for(const id of ['tokens','seed','view','metric'])get(id).onchange=render;
render();
</script></html>
"""


def render(root):
    with (root / "scores.csv").open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 576
    write_chart(root, PAGE, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, nargs="?", default=ROOT / "muon" / "rms" / "startup"
    )
    render(p.parse_args().root)
