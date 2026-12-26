"""Build the self-contained evaluation precision comparison from audited scores."""

import csv
import json

from .report_situ_packed_restart import task

HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>E128 · Evaluation precision</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;max-width:1060px;padding:3% 4%;font:16px/1.5 system-ui,sans-serif;background:#f3f6f7;color:#183341;font-variant-numeric:tabular-nums}
header{color:#00715d;font-size:.82rem;font-weight:750;letter-spacing:.14em}
h1{letter-spacing:-.035em;line-height:1.15;font-size:clamp(26px,4vw,40px);margin:.35em 0}
h2{font-size:1.2rem;margin:0 0 .25em}p{max-width:90ch;margin:.45em 0 1em}
nav{display:flex;gap:1rem;flex-wrap:wrap}
label{font-weight:600;font-size:.87rem}
select{display:block;border:1px solid #acbbc2;border-radius:5px;padding:.5em;background:white;color:inherit;font:inherit}
article{background:white;border:1px solid #dae3e7;border-radius:12px;padding:1.1rem;margin-top:1.2rem}
.scroll{overflow-x:auto}svg{display:block;width:100%;min-width:670px;fill:#345665;font-size:15px}
small{color:#486473}a{color:#006b61}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:.93rem}
th,td{padding:.45em .7em;border-bottom:1px solid #dfe8eb;text-align:right}
td:first-child,th:first-child{text-align:left}
.good{color:#00735c}.bad{color:#9f4111}
</style>
<header>RTX &nbsp; / &nbsp; E128 &nbsp; / &nbsp; 32,768 TARGETS PER UPDATE</header>
<h1>Where does MXFP8 evaluation help?</h1>
<p>Each seed uses the same NVFP4 training trajectory for all five readouts. Only the evaluation arithmetic changes. Attention itself stays in BF16. The experts include both the shared branch and the routed bank.</p>
<nav>
<label>Optimizer<select id="opt"><option value="muon">Muon</option><option value="adamw">AdamW</option></select></label>
<label>Metric<select id="metric"><option value="loss">Loss · nats per byte</option><option value="accuracy">Accuracy · %</option></select></label>
<label>Window<select id="step"><option value="0">Mean of five steps</option><option>2600</option><option>2700</option><option>2800</option><option>2900</option><option>3000</option></select></label>
<label>Compare with<select id="base"><option value="native">NVFP4 evaluation</option><option value="baseline">MXFP8 training and evaluation</option></select></label>
</nav>
<article>
<h2 id="title"></h2>
<small id="key"></small>
<div class="scroll"><svg viewBox="0 0 905 268" role="img" aria-labelledby="title key" id="chart"></svg></div>
<small>Each gray dot is one paired seed. The colored bar shows their mean. Green favors the selected readout. Hover any dot for its exact value.</small>
</article>
<article>
<h2>Held-out results</h2>
<small>Columns 711–713 give absolute scores by seed. The last column always uses the paired one-sided 95% limits at step 3,000 for both metrics against full MXFP8 training.</small>
<div class="scroll"><table><thead><tr><th>MXFP8 at evaluation</th><th>711</th><th>712</th><th>713</th><th>Mean</th><th>Both limits</th></tr></thead><tbody id="results"></tbody></table></div>
</article>
<p><a href="scores.csv">All scores</a> · <a href="summary.csv">Endpoint bounds</a> · <a href="timing.csv">Training clocks</a> · <a href="protocol.md">Protocol</a></p>
<script>
const [scores,summary]=DATA;
const get=id=>document.getElementById(id), avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const labels={native:'None',last:'Final block',attention:'QKV and O',experts:'All experts',mx:'Both families',baseline:'MXFP8 training control'};
function render(){
 const [o,m,t,b]=['opt','metric','step','base'].map(k=>get(k).value), acc=m==='accuracy', digits=acc?4:6;
 const visible=scores.filter(r=>r.opt===o && (+t===0||+r.step===+t));
 const values=k=>[711,712,713].map(s=>avg(visible.filter(r=>+r.seed===s).map(r=>Number(r[k+'_'+m])*(acc?100:1))));
 const ref=values(b), data=Object.keys(labels).map(k=>{
  const v=values(k), delta=v.map((x,i)=>x-ref[i]);
  const gate=summary.find(r=>r.opt===o&&r.view===k&&r.window==='end');
  return {k,v,delta,pass:gate?gate.pass==='True'?'Pass':'Miss':'Reference'};
 });
 const pts=data.slice(0,5), scale=266/Math.max(1e-9,...pts.flatMap(p=>p.delta.map(Math.abs))), zero=490;
 get('title').textContent=acc?'Accuracy change in percentage points':'Loss change in nats per byte';
 get('key').textContent=(acc?'Higher is better. ':'Lower is better. ')+(Number(t)?'Step '+t:'Steps 2,600 to 3,000')+' compared with '+get('base').selectedOptions[0].textContent+'.';
 let s='<line x1="490" y1="14" x2="490" y2="243" stroke="#8195a2"/><text x="490" y="260" text-anchor="middle">0</text>';
 pts.forEach(({k,delta},i)=>{
  const y=36+46*i, d=avg(delta), x=zero+d*scale, col=d===0?'#345665':(acc?d>0:d<0)?'#00806d':'#b55219';
  s+='<text x="4" y="'+(y+5)+'">'+labels[k]+'</text><rect x="'+Math.min(x,zero)+'" y="'+(y-8)+'" width="'+Math.abs(x-zero)+'" height="16" fill="'+col+'"/>';
  s+='<text x="899" text-anchor="end" y="'+(y+5)+'" fill="'+col+'">'+(d>0?'+':'')+d.toFixed(digits)+'</text>';
  delta.forEach((v,j)=>s+='<circle cx="'+(zero+v*scale)+'" cy="'+(y+10*(j-1))+'" r="4" fill="#657889" stroke="white"><title>Seed '+(711+j)+' · '+v.toFixed(digits)+'</title></circle>');
 });
 get('chart').innerHTML=s;
 get('results').innerHTML=data.map(({k,v,pass})=>'<tr><td>'+labels[k]+'</td>'+[...v,avg(v)].map(x=>'<td>'+x.toFixed(digits)+'</td>').join('')+'<td class="'+(pass==='Pass'?'good':pass==='Miss'?'bad':'')+'">'+pass+'</td></tr>').join('');
}
document.querySelectorAll('select').forEach(e=>e.onchange=render);render();
</script>
</html>
"""


def plot(root):
    tables = []
    for name, n in (("scores", 30), ("summary", 20)):
        with (root / f"{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == n
        tables.append(rows)
    data = json.dumps(tables, separators=(",", ":")).replace("<", r"\u003c")
    (root / "index.html").write_text(HTML.replace("=DATA;", "=" + data + ";"))


if __name__ == "__main__":
    plot(task.ROOT)
