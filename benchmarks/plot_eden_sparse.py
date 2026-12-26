"""Standalone interactive paired learning curves from the sparse pilot."""

import argparse
import json
from pathlib import Path

from .report_eden_sparse import CELLS, SEEDS, cell, summarize

PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SiTU precision study</title>
<style>
body{font:16px/1.5 system-ui;margin:4vw auto;width:min(92vw,1100px);color:#163143;background:#f6f9fb}
h1,h2,p{margin:8px 0}h2{font-size:19px}header{font-size:13px;letter-spacing:2px;color:#126560;font-weight:700}
select,label{font:inherit;margin:8px 12px 8px 0}select{padding:6px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:14px}
article{padding:12px;background:white;border:1px solid #d9e3ea;border-radius:9px}
svg{display:block;width:100%;font:13px system-ui;fill:#49616c}
span{display:inline-block;font-weight:600;margin-right:20px}
small{color:#436071}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:6px;text-align:right;border-top:1px solid #d9e3ea}td:first-child,th:first-child{text-align:left}
</style>
<header>RTX 5090 &nbsp; / &nbsp; 81.9M SPARSE SiTU</header>
<h1>Where does precision matter?</h1>
<p>Each line shows which layers switched to NVFP4. All other tested layers use MXFP8.</p>
<label>Metric <select id="field"><option value="loss">Held-out loss (nats)</option>
<option value="accuracy">Accuracy (%)</option><option value="common">BF16 readout loss</option>
<option value="clipped">Clipped steps (%)</option><option value="rate">Training (k tokens/s)</option></select></label>
<label>Seed <select id="seed"><option value="all">Mean of three</option><option>711</option><option>712</option><option>713</option></select></label>
<label><input id="diff" type="checkbox" checked> Difference from MXFP8</label>
<p id="legend"></p><main></main>
<p><small>Each point uses the same training tokens per step. Accuracy differences are percentage points. Rate excludes compilation, validation and the first 100 steps. Gradient clipping and rate cover the previous 100 steps. The router balances a whole batch. This pilot does not measure cached decoding.</small></p>
<script>
const data=DATASET;
const labels={control:"MXFP8",projection:"QKV + O",experts:"SiTU experts",both:"Both"};
const color={control:"#506987",projection:"#b25112",experts:"#6646b6",both:"#08786d"};
const el=id=>document.getElementById(id);
el("legend").innerHTML=Object.keys(labels).map(k=>'<span style="color:'+color[k]+'">● '+labels[k]+'</span>').join("");
function render(){
const field=el("field").value, seed=el("seed").value, diff=el("diff").checked;
const start=field==="rate"?2:1;
const digits=["loss","common"].includes(field)?4:2;
const steps=Array.from({length:7-start},(_,i)=>start+i);
const mean=v=>v.reduce((x,y)=>x+y,0)/v.length;
const panels=Object.entries(data).map(([optimizer,arms])=>{
const seeds=seed==="all"?Object.keys(arms):[seed];
function metric(s,k,i){return arms[s][k][i][field]}
let series=Object.keys(labels).map(k=>[k,steps.map(i=>mean(seeds.map(s=>metric(s,k,i)-(diff?metric(s,"control",i):0))))]);
return {optimizer,series}});
const values=panels.flatMap(p=>p.series.flatMap(([k,v])=>v));
let lo=Math.min(...values),hi=Math.max(...values),pad=(hi-lo)*.08||1;lo-=pad;hi+=pad;
const x=i=>78+i*386/(steps.length-1),y=v=>240-216*(v-lo)/(hi-lo);
document.querySelector("main").innerHTML=panels.map(({optimizer,series})=>{
let svg='<svg viewBox="0 0 492 285" role="img" aria-label="'+optimizer+' learning by update">';
for(let i=0;i<=4;i++){const t=lo+i*(hi-lo)/4;svg+='<path stroke="#e1e9ef" d="M72 '+y(t)+'H470"/><text x="65" text-anchor="end" y="'+(y(t)+4)+'">'+t.toFixed(digits)+'</text>'}
steps.forEach((s,i)=>svg+='<text text-anchor="middle" x="'+x(i)+'" y="265">'+(s*100)+'</text>');
for(let [k,v] of series){
svg+='<polyline stroke="'+color[k]+'" stroke-width="2.5" fill="none" points="'+v.map((a,i)=>x(i)+','+y(a)).join(" ")+'"/>';
v.forEach((a,i)=>svg+='<circle r="4" fill="'+color[k]+'" cx="'+x(i)+'" cy="'+y(a)+'"><title>'+labels[k]+' at step '+steps[i]*100+' = '+a.toFixed(digits)+'</title></circle>')}
return '<article><h2>'+optimizer+'</h2>'+svg+'</svg><table><tr><th>NVFP4 layers</th><th>Step 300</th><th>Step 600</th></tr>'+series.map(([k,v])=>'<tr><td style="color:'+color[k]+'">'+labels[k]+'</td><td>'+v[3-start].toFixed(digits)+'</td><td>'+v.at(-1).toFixed(digits)+'</td></tr>').join("")+'</table></article>'}).join("")}
document.querySelectorAll("select,input").forEach(input=>input.onchange=render);render()
</script>"""


def plot(root):
    summarize(root)
    data = {}
    for opt in ("AdamW", "Muon+AdamW"):
        data[opt] = {}
        for seed in SEEDS:
            arms = data[opt][seed] = {}
            for label, spec in CELLS.items():
                rows = cell(root, opt, seed, *spec)["records"]
                arms[label] = [
                    {
                        "loss": r["native"]["loss"],
                        "accuracy": 100 * r["native"]["accuracy"],
                        "common": r["common"]["loss"],
                        "clipped": r.get("clipped"),
                        "rate": r["tokens_per_second"] / 1000
                        if "tokens_per_second" in r
                        else None,
                    }
                    for r in rows
                ]
    (root / "sparse" / "index.html").write_text(
        PAGE.replace("DATASET", json.dumps(data, allow_nan=False))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    plot(p.parse_args().root)
