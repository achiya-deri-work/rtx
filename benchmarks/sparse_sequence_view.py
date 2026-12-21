"""Create one self-contained HTML comparison from sparse_sequence_report output."""

import argparse
import json
from pathlib import Path


def render(summary, optimizations=None):
    data = {}
    for name, result in summary.items():
        tables = {k: result[k] for k in ("operation", "backend", "component", "phase")}
        tables["tokens"] = result["events"]["tokens"]
        tables["ms"] = [sample[3] for sample in result["events"]["ms"]]
        data[name] = tables
    if optimizations is not None:
        for size, pair in optimizations["traces"].items():
            source = summary[f"s{size}"]["events"]
            if pair["before"]["signature"] != source["signature"]:
                raise ValueError("The optimization study used a different control checkpoint")
            after = pair["after"]
            data[f"opt{size}"] = dict(
                **after["breakdown"], operation=after["operations"], tokens=source["tokens"],
                ms=[sample[3] for sample in after["events_ms"]],
            )
    return HTML.replace("__PROFILE__", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c"))


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · Sequence training profile</title>
<style>
* {box-sizing:border-box}
body {margin:0 auto;max-width:1280px;background:#f7f8f6;color:#142c33;padding:4vw;
      font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1 {font-size:clamp(27px,4vw,43px);letter-spacing:-.04em;line-height:1.15;margin:10px 0}
h2 {font-size:20px;margin:1.4em 0 .5em;letter-spacing:-.02em}
p {max-width:86ch;margin:8px 0;color:#475e65}
header {border-top:4px solid #142c33;padding:16px 0}
small,label {font-weight:650;font-size:12px;letter-spacing:.04em}
section {display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}
article,.scroll {border:1px solid #d2dedc;border-radius:9px;background:white}
article {padding:18px 22px}
article strong {display:block;font-size:30px;letter-spacing:-.03em}
nav {display:flex;gap:12px;align-items:end;flex-wrap:wrap;margin:15px 0}
input,select {display:block;border:1px solid #aabebf;border-radius:5px;background:white;
              min-height:39px;color:inherit;font:14px system-ui;padding:7px 9px;margin-top:4px}
.scroll {overflow:auto;max-height:75vh}
table {border-collapse:collapse;width:100%;font-size:14px;text-align:right;white-space:nowrap}
td,th {padding:9px 13px;border-bottom:1px solid #e2e9e9}
thead {position:sticky;top:0;background:#e6edeb;z-index:1}
td:first-child,th:first-child {text-align:left}
td:first-child span {display:block;font-size:11px;letter-spacing:.04em;color:#526971}
td.bar {min-width:108px;background:linear-gradient(to right,var(--shade) var(--w),transparent var(--w))}
tr:hover {background:#f1f6f6}
button {cursor:pointer;background:transparent;border:0;color:inherit;font:inherit;padding:0}
#note {font-size:13px;margin-top:15px}
a {color:#11635e}
</style>
<header><small>RTX 5090 &nbsp; / &nbsp; 303M SPARSE BYTE MLM &nbsp; / &nbsp; SEED 843</small>
<h1>Sequence training profile</h1>
<p>512 tokens per sequence, 60 experts, top 4. Each 2× update processes 30 sequences and each 4× update processes 60.</p></header>
<nav>
<label>Comparison<select id="pair"><option value="s2,s4">2× vs 4× Sequence</option></select></label>
<label>Work per column<select id="work"><option value="1">One update</option><option value="30720">30,720 tokens</option></select></label>
</nav>
<section id="cards"></section>
<p id="context"></p>
<h2>Where the GPU spends time</h2>
<nav>
<label>Breakdown<select id="view"><option value="component">Component</option><option value="operation">Operation</option>
<option value="phase">Phase</option><option value="backend">Backend</option></select></label>
<label>Hardware counter<select id="metric"></select></label>
<label>Filter<input type="search" id="query" placeholder="Try Muon or pack"></label>
</nav>
<div class="scroll"><table><thead id="heading"></thead><tbody id="body"></tbody></table></div>
<p id="note"></p>
<p>Cards use the mean of 50 CUDA event timings with GPU-resident data. The table uses 10 Nsight Systems steps.
Concurrent work shares elapsed time equally. Model overhead includes copies, clears and gaps across forward and backward.
Positive deltas mean more time in the right column.</p>
<p>Counter columns use one matched update per fixed batch. Traffic comes from one DRAM pass.
Utilization and stall percentages describe individual kernels, weighted by trace time.
A dash means no usable measurement. Filtering affects only the table.</p>
<p><a href="operations.csv">Operation CSV</a> · <a href="summary.json">Full timing series and summary</a></p>
<script>
const data=__PROFILE__;
const labels={s2:'2× Sequence',s4:'4× Sequence',r4:'Original random',f4v2:'Optimized random',opt2:'2× P0–P3',opt4:'4× P0–P3'};
const select=id=>document.getElementById(id);
if(data.r4 && data.f4v2) {
 select('pair').add(new Option('Original vs optimized random','r4,f4v2'));
 select('pair').add(new Option('4× Sequence vs optimized random','s4,f4v2'));
}
if(data.opt2 && data.opt4) {
 select('pair').add(new Option('2× original vs P0–P3','s2,opt2'));
 select('pair').add(new Option('4× original vs P0–P3','s4,opt4'));
 select('pair').add(new Option('2× vs 4× with P0–P3','opt2,opt4'));
}
const metrics={launches:'Launches',gb:'DRAM GB',l2:'L2 GB',dram:'DRAM %',l2_util:'L2 %',sm:'SM %',
 tensor:'Tensor %',occupancy:'Occupancy %',issue:'Issue %',long:'Long scoreboard %',barrier:'Barrier %'};
for (const [k,v] of Object.entries(metrics)) select('metric').add(new Option(v,k));
select('metric').value='gb';
let order=2,dir=-1;
function build() {
 const [a,b]=select('pair').value.split(','), view=select('view').value, key=select('metric').value;
 const timingOnly=b.startsWith('opt');
 select('metric').disabled=timingOnly;
 if(timingOnly && key!=='launches'){select('metric').value='launches';return build()}
 select('context').textContent=timingOnly?'P0–P3 has timeline measurements only. Use the paired replay results in the study for speedups.':'';
 const query=select('query').value.trim().toLowerCase(), work=Number(select('work').value);
 const factor=k=>work===1?1:work/data[k].tokens, ms=k=>factor(k)*data[k].ms.reduce((x,y)=>x+y)/data[k].ms.length;
 const rate=k=>data[k].tokens*factor(k)/ms(k);
 const card=(k,v,t)=>'<article><small>'+k+'</small><strong>'+v+'</strong>'+t+'</article>';
 select('cards').innerHTML=[a,b].map(k=>card(labels[k],ms(k).toFixed(2)+' ms',rate(k).toFixed(1)+' kTok/s')).join('')+
   card('Throughput ratio',(rate(b)/rate(a)).toFixed(3)+'×',labels[b]+' / '+labels[a]);
 const rows=new Map();
 for(const [idx,k] of [a,b].entries()) for(const r of data[k][view]) {
   const parts=[r.phase,r.component,r.op,r.backend].filter(Boolean);
   const id=parts.join(' / ');
   if(!id.toLowerCase().includes(query)) continue;
   if(!rows.has(id)) rows.set(id,[id,0,0,0,null,null,parts]);
   const z=rows.get(id);
   z[1+idx]=r.mean_ms*factor(k);
   z[3]=z[2]-z[1];
   let value=key==='gb'?(r.single_read+r.single_write)/1e9:key==='l2'?r.l2/1e9:r[key];
   if(Number.isFinite(value)) z[4+idx]=value*(['gb','l2','launches'].includes(key)?factor(k):1);
 }
 const values=[...rows.values()].sort((x,y)=>order===0?dir*x[0].localeCompare(y[0]):dir*((x[order]??-1)-(y[order]??-1)));
 const max=Math.max(.001,...values.flatMap(z=>[z[1],z[2]]));
 const names=['Work',labels[a]+' ms',labels[b]+' ms','Δ ms','Left '+metrics[key],'Right '+metrics[key]];
 select('heading').innerHTML='<tr>'+names.map((s,i)=>'<th><button data-i="'+i+'">'+s+(i===order?(dir===1?' ↑':' ↓'):'')+'</button></th>').join('')+'</tr>';
 const bar=(v,color)=>'<td class="bar" style="--w:'+100*v/max+'%;--shade:'+color+'">'+v.toFixed(3)+'</td>';
 const cell=v=>v===null?'—':v.toFixed(key==='gb'||key==='l2'?3:1);
 select('body').innerHTML=values.map(z=>'<tr><td><span>'+z[6].slice(0,-1).join(' / ')+'</span>'+z[6].at(-1)+'</td>'+
 bar(z[1],'#d4e9f7')+bar(z[2],'#c4ebdd')+'<td>'+(z[3]>0?'+':'')+z[3].toFixed(3)+'</td><td>'+cell(z[4])+'</td><td>'+cell(z[5])+'</td></tr>').join('');
 select('note').textContent=values.length+' rows · visible time '+[1,2].map(i=>values.reduce((v,r)=>v+r[i],0).toFixed(3)+' ms').join(' / ');
}
for(const key of ['view','pair','metric','work','query']) select(key).addEventListener('input',build);
select('heading').onclick=e=>{const i=e.target.dataset.i;if(i!==undefined){dir=+i===order?-dir:-1;order=+i;build()}};
build();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--optimizations", type=Path, help="Include paired P0–P3 timeline comparisons")
    args = parser.parse_args()
    root = args.directory
    extra = json.loads(args.optimizations.read_text()) if args.optimizations else None
    (root / "index.html").write_text(render(json.loads((root / "summary.json").read_text()), extra))
