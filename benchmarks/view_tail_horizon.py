"""Build a standalone fixed-token versus fixed-time training comparison."""

import csv
import json
from pathlib import Path

ROOT = Path("docs/nvfp4_goal/tail/precision/batch/horizon")
HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · Muon training budgets</title>
<style>
body{max-width:1180px;margin:30px auto;padding:0 16px;background:#f5f7f8;color:#16304a;font:16px/1.5 system-ui,sans-serif}
h1,h2{letter-spacing:-.025em;margin:.25em 0}h1{font-size:clamp(1.8rem,4vw,2.6rem)}
small,a{color:#3a5975}a{text-underline-offset:.22em}
select{font:inherit;padding:.3em;color:inherit;border:1px solid #afc0d2;border-radius:6px;background:white}
label{display:inline-block;margin:8px 16px 8px 0}#panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:16px}
article,section{background:white;padding:16px;border:1px solid #d4dfe5;border-radius:12px;overflow:auto}
article{margin:16px 0}svg{width:100%;font:13px system-ui;display:block}
table{width:100%;font-size:14px;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:7px 5px;text-align:right;border-bottom:1px solid #e2eaf0}td:first-child,th:first-child{text-align:left}
header{color:#31627c;font-size:13px;letter-spacing:.1em;font-weight:bold}
</style><header>RTX &nbsp; / &nbsp; 8,192 TARGETS PER UPDATE</header>
<h1>How much learning does the extra throughput buy?</h1>
<p>16 blocks · width 512 · per-head QKV Muon · BF16 attention · 524,288 held-out byte targets</p>
<label>Metric <select id="metric"><option value="loss">Loss</option><option value="accuracy">Accuracy</option></select></label>
<label>Readout <select id="mode"><option value="native">Native</option><option value="common">Common BF16</option></select></label>
<label>Seed <select id="seed"><option value="">Four-seed mean</option><option>713</option><option>714</option><option>715</option><option>716</option></select></label>
<label><input id="delta" type="checkbox" checked> Difference from MXFP8</label>
<p id="unit"></p><div id="panels"></div>
<article><h2>What the two budgets mean</h2>
<p>Each point comes from a trained checkpoint. Equal data uses the same number of updates. Equal time gives each faster recipe additional updates using measured throughput on the same board. The horizontal axis uses the reference's update count. Time excludes setup, staging, warmup differences and evaluation.</p>
<p>Tables average the last five observations. The mixed recipe uses MXFP8 for V and O forward. Its other hidden projections and every hidden backward GEMM use NVFP4. Common BF16 evaluates all three sets of trained weights in BF16.</p>
<a href="protocol.md">Protocol</a> · <a href="points.csv">All observations</a> · <a href="effects.csv">Paired intervals</a> · <a href="../timings.csv">Throughput</a></article>
<script>
const data=RECORDS, el=k=>document.getElementById(k), arms=['mx','pre','vo'],
names=['MXFP8','NVFP4','MXFP8 V/O'], colors=['#1d5483','#b44d13','#067868'];
const xs=[...new Set(data.map(d=>d.reference_step))],avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
function render(){
 const acc=el('metric').value==='accuracy', key=el('mode').value+'_'+el('metric').value, delta=el('delta').checked;
 const rows=data.filter(d=>!el('seed').value||d.seed==el('seed').value);
 const sets=['data','time'].map(budget=>arms.map(arm=>xs.map(n=>{
   const r=rows.filter(d=>d.budget==budget&&d.reference_step===n);
   const value=a=>avg(r.filter(d=>d.arm===a).map(d=>d[key]));
   return (value(arm)-(delta?value('mx'):0))*(acc?100:1);
 })));
 const ys=sets.flat(2),min=Math.min(...ys),max=Math.max(...ys),pad=Math.max((max-min)*.12,.0001);
 const x=t=>71+(t-xs[0])*405/(xs.at(-1)-xs[0]),y=v=>20+205*(max+pad-v)/(max-min+2*pad);
 const fmt=v=>(delta&&v>0?'+':'')+v.toFixed(acc?3:5);
 el('unit').textContent=(acc?(delta?'Percentage points':'Accuracy (%)'):'Loss in nats per target')+' · '+(acc?'higher':'lower')+' is better';
 el('panels').innerHTML=sets.map((set,b)=>{
   let s='<svg viewBox="0 0 500 273" role="img" aria-label="Validation by reference step">';
   for(let j=0;j<=4;j++){const v=min+(max-min)*j/4;
    s+='<path stroke="#dce5eb" d="M71 '+y(v)+'h405"/><text fill="#4f6578" text-anchor="end" x="64" y="'+(y(v)+4)+'">'+v.toFixed(acc?2:4)+'</text>';}
   for(const n of xs.slice(0,4).concat(xs.at(-1))) s+='<text fill="#4f6578" text-anchor="middle" x="'+x(n)+'" y="240">'+n+'</text>';
   s+='<text text-anchor="middle" x="274" y="265" fill="#4f6578">MXFP8 update</text>';
   let table='<table><tr><th>Hidden linears</th><th>Late mean</th><th>Last step</th></tr>';
   set.forEach((vs,i)=>{
     s+='<polyline fill="none" stroke="'+colors[i]+'" stroke-width="2.2" points="'+vs.map((v,j)=>x(xs[j])+','+y(v)).join(' ')+'"/>';
     vs.forEach((v,j)=>s+='<circle fill="'+colors[i]+'" cx="'+x(xs[j])+'" cy="'+y(v)+'" r="3"><title>'+names[i]+' · '+xs[j]+' · '+fmt(v)+'</title></circle>');
     const ns=rows.filter(d=>d.arm===arms[i]&&d.budget===(b?'time':'data')&&d.reference_step===xs.at(-1)).map(d=>d.actual_step);
     table+='<tr><td style="color:'+colors[i]+'">● '+names[i]+'</td><td>'+fmt(avg(vs.slice(-5)))+'</td><td>'+[...new Set(ns)].sort().join('–')+'</td></tr>';
   });
   return '<section><h2>'+(b?'Equal projected time':'Equal data')+'</h2>'+s+'</svg>'+table+'</table></section>';
 }).join('');
}
document.addEventListener('change',render);render();
</script></html>"""


def build(root):
    with (root / "points.csv").open() as f:
        rows = [
            {k: v if k in ("budget", "arm") else float(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]
    if len(rows) != 216:
        raise ValueError("Incomplete paired series")
    (root / "index.html").write_text(
        HTML.replace("RECORDS", json.dumps(rows, allow_nan=False))
    )


if __name__ == "__main__":
    build(ROOT)
