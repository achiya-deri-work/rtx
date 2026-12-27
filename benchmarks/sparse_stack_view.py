"""Render the 303M trace as a self-contained offline operation explorer."""

import csv
import gzip
import json
import sys
from pathlib import Path

HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RTX · 303M sparse training</title>
<style>
*{box-sizing:border-box}body{background:#f3f6f9;color:#142c42;font:15px/1.5 system-ui;margin:0}
main{max-width:1390px;margin:auto;padding:3vw}h1{font-size:clamp(24px,3vw,44px);margin:.2em 0;letter-spacing:-.04em}
h2{font-size:21px;margin:1.4em 0 .3em}p{max-width:940px;color:#425b70}
small{color:#506579;font-weight:700;letter-spacing:.08em}section{background:white;border-radius:12px;padding:18px;margin:18px 0}
#breakdown div{display:grid;grid-template-columns:minmax(110px,210px) 1fr 84px 60px;align-items:center;margin:6px 0;gap:6px}
i{display:block;height:13px;background:#147e85;border-radius:2px}b{font-variant-numeric:tabular-nums;text-align:right}
input,select{background:white;color:inherit;border:1px solid #bdcddd;padding:9px;border-radius:5px;font:inherit;max-width:100%}
nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.scroll{overflow:auto;max-height:70vh}table{font-size:13px;border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:8px 10px;border-bottom:1px solid #e7eef2}
th{position:sticky;top:0;cursor:pointer;background:#153449;color:white}td:nth-child(-n+3),th:nth-child(-n+3){text-align:left}
tbody tr:hover{background:#f1f8ff}td:first-child{font-weight:600}footer{margin:12px 0;color:#506579;font-size:13px}
#breakdown div[data-group]{cursor:pointer;border-radius:4px}
#breakdown div[data-group]:hover,#breakdown div.active{background:#edf6fa}
#breakdown div.active i{background:#db772c}
.stats{display:flex;gap:12px;flex-wrap:wrap}.stats article{flex:1;min-width:190px;background:#edf4f8;border-radius:8px;padding:14px}
.stats strong{display:block;font-size:22px;color:#153449}.stats span{color:#425b70;font-size:13px}
</style>
<main><small>RTX 5090 &nbsp; / &nbsp; TORCH 2.15 &nbsp; / &nbsp; CUTE DSL 4.9</small>
<h1>303M sparse encoder training</h1>
<p>Eight D768 layers · 15 × 512 tokens · MXFP8 bidirectional attention · 60 H256 experts per layer · top four · NVFP4 forward and MXFP8 backward · hybrid scales · compact AdamW</p>
<section><small>WARM GRAPH MEDIAN</small><h2 id="headline" style="margin-top:0"></h2>
<div class="stats"></div><p id="note"></p><div id="breakdown"></div></section>
<h2>Explore kernel time</h2>
<p>Select a component above to filter. Select it again to clear. Select a column header to sort. Times are cumulative across eight layers per step. The encoder has no shared expert.</p>
<nav><input type="search" id="query" placeholder="Find an operation" aria-label="Find operation"></nav>
<section><div id="summary"></div><div class="scroll"><table><thead></thead><tbody></tbody></table></div>
<footer>DRAM and L2 show throughput relative to sustained peak. TC shows tensor pipe activity. Issue measures warp issue activity. Long SB shows long scoreboard stalls. These diagnostics are time-weighted and overlap. A dash means no counter. Traffic uses single-pass replay. MB uses decimal units.</footer></section>
<footer>Timing uses the ordinary CUDA graph. Kernel times use five Nsight Systems replays. Counters use the same recorded repair rounds under Nsight Compute. Clock and cache differences between passes can affect utilization. See the accompanying report for method and limits.</footer></main>
<script>
const data=__REPORT__, $=q=>document.querySelector(q), total=data.trace_us, items=data.kernels;
const med=data.step_ms.p50[2];
$('#headline').textContent=med.toFixed(2)+' ms per step  ·  '+(7680/med).toFixed(1)+'k tokens/s';
$('#note').textContent='The profiled step averaged '+(total/1000).toFixed(2)+' ms. Percentages use that trace as their denominator.';
if(data.armD){
 const {p50,p95,p99}=data.step_ms;
 const metrics=[['Model graph',p50[0],p95[0],p99[0]],['Optimizer graph',p50[1],p95[1],p99[1]],
                ['Changing windows',data.wall.p50,data.wall.p95,data.wall.p99]];
 for(const [name,v,p,q] of metrics){
   let card=document.createElement('article');
   card.innerHTML='<small>'+name.toUpperCase()+'</small><strong>'+v.toFixed(2)+' ms</strong><span>p95 '+p.toFixed(2)+' · p99 '+q.toFixed(2)+' ms</span>';
   $('.stats').append(card);
 }
 $('#note').textContent+=' Timings cover 100 samples per workload. The trace splits concurrent QKV gradient time equally between the two kernels.';
}
const times={};for(const x of items)times[x.component]=(times[x.component]||0)+x.us;
times['Copies, fills and gaps']=total-items.reduce((a,x)=>a+x.us,0);
for(const [k,v] of Object.entries(times).sort((a,b)=>b[1]-a[1])){
 let div=document.createElement('div');div.innerHTML='<span>'+k+'</span><i style="width:'+100*v/Math.max(...Object.values(times))+'%"></i><b>'+(v/1000).toFixed(2)+' ms</b><b>'+(100*v/total).toFixed(1)+'%</b>';$('#breakdown').append(div);
 if(items.some(x=>x.component===k)){
   div.dataset.group=k;div.tabIndex=0;div.setAttribute('role','button');
   div.onclick=()=>{filters.component.value=filters.component.value===k?'':k;render()};
   div.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();div.click()}};
 }}
let filters={},sort='us',dir=-1;
for(const k of ['component','phase','backend']){
 let s=document.createElement('select');s.setAttribute('aria-label',k);
 s.add(new Option('All '+({component:'components',phase:'phases',backend:'implementations'})[k],''));
 for(const v of [...new Set(items.map(x=>x[k]))].sort())s.add(new Option(v,v));
 s.onchange=render;filters[k]=s;$('nav').append(s)}
for(const x of items){x.share=100*x.us/total;x.avg=x.us/x.calls;if(x.read!=null)x.mb=(x.read+x.write)/1e6}
const columns={op:'Operation',phase:'Phase',backend:'Implementation',calls:'Calls',us:'µs',share:'Step %',avg:'µs/call',mb:'MB',dram:'DRAM %',l2_util:'L2 %',tensor:'TC %',issue:'Issue %',long:'Long SB %'};
const tr=$('thead').insertRow();
for(const [k,v] of Object.entries(columns)){
 let th=document.createElement('th');th.textContent=v;th.tabIndex=0;th.onclick=()=>{dir=k==sort?-dir:(typeof items[0][k]=='string'?1:-1);sort=k;render()};
 th.onkeydown=e=>{if(e.key=='Enter')th.click()};tr.append(th)}
function render(){
 for(const d of document.querySelectorAll('[data-group]')){
   let selected=d.dataset.group===filters.component.value;
   d.classList.toggle('active',selected);d.setAttribute('aria-pressed',String(selected));
 }
 let list=items.filter(x=>Object.entries(filters).every(([k,v])=>!v.value||x[k]==v.value)&&x.op.toLowerCase().includes($('#query').value.toLowerCase()));
 list.sort((a,b)=>typeof a[sort]=='string'?dir*a[sort].localeCompare(b[sort]):dir*((a[sort]??-1)-(b[sort]??-1)));
 let sum=list.reduce((a,x)=>a+x.us,0);
 $('#summary').textContent=list.length+' groups · '+list.reduce((a,x)=>a+x.calls,0)+' launches · '+(sum/1000).toFixed(3)+' ms · '+(100*sum/total).toFixed(1)+'% of step';
 let body=$('tbody');body.replaceChildren();
 for(const x of list){let row=body.insertRow();row.title=x.component;
 for(const k of Object.keys(columns)){let v=x[k],td=row.insertCell();td.textContent=v==null?'—':typeof v=='string'||k=='calls'?v:v.toFixed(k=='share'?2:1);
 if(['dram','tensor','l2_util'].includes(k)&&v>0)td.style.background='rgba(15,148,140,'+Math.min(v/260,.45)+')'}}
}
$('#query').oninput=render;render()
</script></html>"""


def export(archive):
    data = json.loads(gzip.decompress(archive.read_bytes()))
    view = {k: data[k] for k in ("trace_us", "kernels", "step_ms")}
    html = HTML
    if data["timing"].get("arm") == "D":
        view.update(armD=True, wall=data["wall_ms"])
        html = html.replace(
            "303M sparse encoder training", "303M sparse encoder training · Arm D"
        ).replace(
            "Eight D768 layers", "Vector MXFP8 QKV · Warp RMSNorm · Eight D768 layers"
        )
    base = archive.with_suffix("")
    base.with_suffix(".html").write_text(
        html.replace("__REPORT__", json.dumps(view, allow_nan=False))
    )
    with base.with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(data["kernels"][0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(data["kernels"])


if __name__ == "__main__":
    export(Path(sys.argv[1]))
