"""Build a self-contained comparison of the routed precision crossover."""

import argparse
import csv
import json
from pathlib import Path

from .plot_situ_bound import HTML, ROOT

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · E32 routed precision</title>
<style>STYLE_HERE</style>
<header>RTX &nbsp; / &nbsp; TRAINING STUDIES</header>
<h1>Forward and backward precision in E32</h1>
<p>Compare four training paths for the routed SiTU experts. Muon updates these experts and AdamW updates all other parameters. Each checkpoint measures 16 held-out batches.</p>
<nav>
<label>Tokens per update<select id="tokens"><option>8192</option><option>4096</option></select></label>
<label>Initialization and order<select id="seed"><option value="">Three-seed mean</option><option>731</option><option>732</option><option>733</option></select></label>
<label>Evaluation<select id="view"><option value="native">Native</option><option value="common">Common BF16</option></select></label>
<label>Metric<select id="metric"><option value="loss">Loss</option><option value="accuracy_pct">Accuracy</option></select></label>
</nav>
<article><h2 id="heading"></h2>
<p id="hint"></p>
<div class="wrap"><table id="results"></table></div>
<p><small>Paths list forward first. The late window averages steps 800, 900 and 1,000. Differences use MXFP8 in both directions as the reference.</small></p>
</article>
<article><h2>Difference from full MXFP8 experts</h2>
<p id="branches"></p><div class="wrap" id="gap"></div>
<h2>Effect of switching one direction to NVFP4</h2>
<p>Each line averages over both settings of the other direction. The two effects add to the full NVFP4 gap. The table below shows how much each effect depends on that other setting.</p>
<p id="directions"></p><div class="wrap" id="effects"></div>
<div class="wrap"><table id="contrast"></table></div></article>
<p>Each mixed path computes both routed forwards and uses the saved state of the backward path. These runs measure learning only. Pool sizes consume different amounts of data.</p>
<p><a href="README.md">Study notes</a> · <a href="protocol.md">Protocol</a> · <a href="scores.csv">Scores</a> · <a href="effects.csv">Paired effects</a></p>
<script>
const data=DATA_HERE, get=id=>document.getElementById(id), steps=Array.from({length:10},(_,i)=>(i+1)*100);
PLOT_HERE
const names=['MXFP8 / MXFP8','MXFP8 / NVFP4','NVFP4 / MXFP8','NVFP4 / NVFP4'];
const colors=['#485a65','#a8470b','#2057bf','#007463'];
const legend=(n,c)=>n.map((s,i)=>'<b style="color:'+c[i]+'">● '+s+'</b>').join(' &nbsp; ');
const avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
const diff=(a,b)=>a.map((v,i)=>v-b[i]);
function render(){
 const loss=get('metric').value==='loss',seed=get('seed').value,view=get('view').value;
 const rows=data.filter(r=>r.tokens===get('tokens').value&&r.view===view&&(!seed||r.seed===seed));
 const curves=['mx_mx','mx_nv','nv_mx','nv_nv'].map(k=>steps.map(s=>avg(rows.filter(r=>r.path===k&&+r.step===s).map(r=>+r[get('metric').value]))));
 const [mm,mn,nm,nn]=curves, digits=loss?5:3, unit=loss?'nats per byte':'percentage points';
 const fmt=v=>v.toFixed(digits), late=v=>avg(v.slice(-3));
 get('heading').textContent=(loss?'Validation loss':'Validation accuracy (%)')+' · '+get('tokens').value+' tokens';
 get('hint').textContent=(loss?'Lower loss':'Higher accuracy')+' is better. Differences in '+unit+'.';
 table('results',[['Forward / Backward','Step 1,000','Difference','Late mean','Late difference'],
 ...curves.map((a,i)=>[names[i],fmt(a[9]),fmt(a[9]-mm[9]),fmt(late(a)),fmt(late(a)-late(mm))])]);
 get('branches').innerHTML=legend(names.slice(1),colors.slice(1));
 plot('gap',curves.slice(1).map((a,i)=>[diff(a,mm),colors[i+1]]),digits-1,true);
 const parts=[diff(nm,mm),diff(nn,mn),diff(mn,mm),diff(nn,nm)];
 const mid=(a,b)=>a.map((v,i)=>(v+b[i])/2);
 get('directions').innerHTML=legend(['Forward','Backward'],[colors[2],colors[1]]);
 plot('effects',[[mid(parts[0],parts[1]),colors[2]],[mid(parts[2],parts[3]),colors[1]]],digits-1,true);
 table('contrast',[['Switch to NVFP4','Keep other path at','Step 1,000','Late mean'],
 ...parts.map((a,i)=>[i<2?'Forward':'Backward',i%2?'NVFP4':'MXFP8',fmt(a[9]),fmt(late(a))])]);
}
for(const id of ['tokens','seed','view','metric'])get(id).onchange=render;
render();
</script></html>
"""


def write_chart(root, page, rows):
    style = HTML.split("<style>", 1)[1].split("</style>", 1)[0]
    plot = (
        "function plot("
        + HTML.split("function plot(", 1)[1].split("function render()", 1)[0]
    )
    html = page.replace("STYLE_HERE", style).replace(
        "PLOT_HERE", plot.replace("AdamW updates", "Training updates")
    )
    (root / "index.html").write_text(
        html.replace("DATA_HERE", json.dumps(rows, separators=(",", ":")))
    )


def render(root):
    with (root / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 480
    write_chart(root, PAGE, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT / "muon" / "directions")
    render(p.parse_args().root)
