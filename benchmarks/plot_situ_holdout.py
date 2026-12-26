"""Render the independent E128 study as one offline interactive page."""

import argparse
import json
from pathlib import Path

from .report_situ_holdout import report, task

HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · E128 replication</title>
<style>
*{box-sizing:border-box}
body{background:#f4f6f5;color:#17303c;font:16px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1040px;padding:3vh 4vw;font-variant-numeric:tabular-nums}
header{letter-spacing:.13em;color:#076e61;font-size:.8rem;font-weight:750}
h1,h2{letter-spacing:-.03em;line-height:1.2;margin:.45em 0}h1{font-size:clamp(1.8rem,4vw,2.5rem)}h2{font-size:1.24rem}
p{max-width:92ch}small{color:#465b66}a{color:#00675c}
nav{display:flex;flex-wrap:wrap;gap:1em}label{font-size:.9rem;font-weight:600}
select{display:block;margin-top:.3em;padding:.5em;background:white;color:inherit;border:1px solid #94acb6;border-radius:5px;font:inherit}
article{background:white;border-radius:12px;padding:1em 1.25em;margin-top:1em;border:1px solid #dce4e5}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:.91rem}
td,th{padding:.55em;text-align:right;border-bottom:1px solid #dce4e5}
th:first-child,td:first-child{text-align:left}
svg{width:100%;min-width:640px;display:block;font-size:14px;fill:#365467}
.ok{color:#00715e}.miss{color:#a14913}
</style>
<header>RTX &nbsp; / &nbsp; E128 &nbsp; / &nbsp; INDEPENDENT REPLICATION</header>
<h1>How much does evaluation precision change the result?</h1>
<p>Each seed trains two models on the same 98.3 million byte targets. The NVFP4 model gets three evaluations on identical weights. Attention arithmetic stays BF16. Only the attention projections and shared and routed experts switch precision.</p>
<nav>
<label>Optimizer<select id="opt"><option value="muon">Muon</option><option value="adamw">AdamW</option></select></label>
<label>Metric<select id="metric"><option value="loss">Loss · nats per byte</option><option value="accuracy">Accuracy · %</option></select></label>
<label>Validation split<select id="split"><option value="primary">Primary</option><option value="adjacent">Adjacent</option></select></label>
</nav>
<article>
<h2>Step 3,000 · paired differences from MXFP8 training</h2>
<p id="rule"></p>
<div class="scroll"><table><thead><tr><th>MXFP8 at evaluation</th><th>721</th><th>722</th><th>723</th><th>Mean Δ</th><th>95% bound</th><th>Both limits</th></tr></thead><tbody id="gates"></tbody></table></div>
<small>Differences are NVFP4-trained minus MXFP8-trained. The primary test is Muon, primary split, final block only. Each bound uses three paired seeds. Both loss and accuracy must pass.</small>
</article>
<article>
<h2>Late validation · absolute scores</h2>
<div id="legend"></div>
<div class="scroll"><svg id="chart" viewBox="0 0 860 268" role="img" aria-label="Mean late validation scores for three evaluation options and the full MXFP8 control"></svg></div>
<small>Dots average three seeds. Hover for the exact value. Each step uses the same held-out 524,288 byte targets per split.</small>
</article>
<article>
<h2>What fits in the same training time?</h2>
<p>Primary split only, native arithmetic for both models. MXFP8 gets the next recorded checkpoint at or above the NVFP4 training time. GPU times start after 12 setup updates and exclude evaluation.</p>
<div class="scroll"><table><thead><tr><th>Seed</th><th>NVFP4 step</th><th>GPU s</th><th>MXFP8 step</th><th>GPU s</th><th>Score Δ</th><th>Training speed</th></tr></thead><tbody id="times"></tbody></table></div>
<small>Training speed uses wall time for updates 101–3,000. These timings are descriptive.</small>
</article>
<p><a href="protocol.md">Protocol</a> · <a href="scores.csv">Raw scores</a> · <a href="summary.csv">Bounds</a> · <a href="trajectory.csv">Training history</a> · <a href="matched_time.csv">Time comparison</a> · <a href="timing.csv">Timing</a></p>
<script>
const data=PAYLOAD, get=k=>document.getElementById(k);
const keys=['native','last','common','baseline'], labels=['None','Final block only','All four blocks','MXFP8 training control'];
const colors=['#b3471f','#008375','#8256b1','#244465'], avg=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
function render(){
 const [o,m,s]=['opt','metric','split'].map(k=>get(k).value);
 const loss=m==='loss', factor=loss?1:100, digits=loss?6:4;
 const selected=r=>r.opt===o&&r.split===s;
 const summary=data.summary.filter(r=>selected(r)&&r.window==='end');
 const scores=data.scores.filter(selected), final=scores.filter(r=>r.step===3000);
 const value=(r,k)=>r[k+'_'+m]*factor, fmt=x=>x.toFixed(digits), delta=x=>(x>0?'+':'')+fmt(x);
 const limit=summary[0][m+'_limit'];
 get('rule').textContent=loss?'Upper loss bound must be below '+delta(limit)+' nats per byte.':'Lower accuracy bound must exceed '+delta(limit)+' percentage points.';
 get('gates').innerHTML=summary.map(r=>{
    const cells=final.map(p=>'<td>'+delta(value(p,r.view)-value(p,'baseline'))+'</td>').join('');
    return '<tr><th>'+labels[keys.indexOf(r.view)]+'</th>'+cells+'<td>'+delta(r[m+'_delta'])+'</td><td>'+delta(r[m+'_bound'])+'</td><td class="'+(r.pass?'ok':'miss')+'">'+(r.pass?'Pass':'Miss')+'</td></tr>';
 }).join('');
 const steps=[2600,2700,2800,2900,3000], series=keys.map(k=>steps.map(t=>avg(scores.filter(r=>r.step===t).map(r=>value(r,k)))));
 const lo=Math.min(...series.flat()), hi=Math.max(...series.flat()), x=i=>110+172*i, y=v=>224-195*(v-lo)/(hi-lo||1);
 let svg='';
 steps.forEach((t,i)=>{
    const v=lo+(hi-lo)*i/4;
    svg+='<path stroke="#dde5e9" d="M94 '+y(v)+'h720"/><text text-anchor="end" x="83" y="'+(y(v)+5)+'">'+fmt(v)+'</text><text x="'+x(i)+'" text-anchor="middle" y="253">'+t+'</text>';
 });
 series.forEach((a,j)=>{
    svg+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="2.5" points="'+a.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';
    a.forEach((v,i)=>{svg+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="4" fill="'+colors[j]+'"><title>'+labels[j]+' · '+steps[i]+' · '+fmt(v)+'</title></circle>';});
 });
 get('chart').innerHTML=svg;
 get('legend').innerHTML=labels.map((v,j)=>'<small style="color:'+colors[j]+'">● '+v+'</small>').join(' &nbsp; ');
 get('times').innerHTML=data.matched_time.filter(r=>r.opt===o&&r.packed_step===3000).map(r=>{
    const speed=data.timing.find(p=>p.opt===o&&p.seed===r.seed&&p.clock==='wall').speedup;
    return '<tr><th>'+r.seed+'</th><td>3,000</td><td>'+r.packed_s.toFixed(2)+'</td><td>'+r.baseline_step+'</td><td>'+r.baseline_s.toFixed(2)+'</td><td>'+delta(loss?r.loss_delta:r.accuracy_delta_pp)+'</td><td>'+speed.toFixed(3)+'×</td></tr>';
 }).join('');
}
document.querySelectorAll('select').forEach(el=>el.onchange=render);
render();
</script>
</html>
"""


def build(folder):
    data = report(folder)
    del data["trajectory"]
    page = HTML.replace(
        "PAYLOAD", json.dumps(data, allow_nan=False, separators=(",", ":"))
    )
    (folder / "index.html").write_text(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=task.ROOT)
    build(p.parse_args().folder)
