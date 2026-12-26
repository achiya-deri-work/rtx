"""Generate the self-contained time to quality explorer from audited results."""

import argparse
import csv
import json
from pathlib import Path

HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>16-block Muon · RTX precision comparison</title>
<style>
body{font:16px system-ui;background:#f3f6f9;color:#192f44;max-width:990px;margin:2em auto;padding:0 1em}
h1,h2{margin:.3em 0;letter-spacing:-.03em}
section{background:white;padding:1em;border:1px solid #dbe3eb;border-radius:12px;margin:1em 0;overflow:auto}
label{display:inline-block;padding:0 .6em .4em 0}select{font:inherit;padding:.3em;color:inherit}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:.5em;border-bottom:1px solid #dbe3eb}td:first-child,th:first-child{text-align:left}
p{line-height:1.5}svg{min-width:550px;width:100%;font-size:13px}.ref{color:#275b9a}.test{color:#ad4417}
</style><h1>Which layers benefit from NVFP4?</h1>
<p>16 blocks · width 512 · 4,096 targets per update · grouped Muon + AdamW · 65,536 held-out targets</p>
<section><h2>Quality at 12.288M training targets</h2>
<p>Four-seed means over steps 2,600–3,000. The indicated precision applies in both directions. All runs keep BF16 attention, RMS prenorm and QK norm.</p>
<div id="scores"></div>
<p>Speedups compare complete updates on each GPU against its own MXFP8 control. Loss is in nats per byte. The BF16 column evaluates the same trained weights with BF16 hidden linears and SiTU.</p></section>
<section>
<label>Candidate <select id="arm"></select></label>
<label>Reference <select id="reference"></select></label>
<label>Seed <select id="seed"><option value="">All four</option><option>713</option><option>714</option><option>715</option><option>716</option></select></label>
<label>Metric <select id="metric"><option value="native_loss">Native loss</option><option value="common_loss">Common BF16 loss</option><option value="native_accuracy">Native accuracy (%)</option><option value="common_accuracy">Common accuracy (%)</option></select></label>
<label>Compare at <select id="axis"><option value="step">Matched updates</option><option value="time">Estimated training time</option></select></label>
<label>Window <select id="range"><option value="2000">Last 1,000 updates</option><option value="500">All windows</option></select></label>
<label><input type="checkbox" id="diff" checked>Difference</label>
<div id="chart"></div>
<p id="description"></p><small>Each point is a five-evaluation mean. Thin lines represent individual seeds. Heavy lines show seed means. The time view uses each GPU’s steady replay rates and linear interpolation. Comparisons between NVFP4 recipes use separate speedups against full MXFP8. Estimates exclude compilation, validation and startup.</small>
</section><section><h2>Paired end-to-end timing against full MXFP8</h2><div id="timings"></div>
<p>16 grouped observations per arm per board. Each observation includes six successive full updates. p99 refers to their averages.</p>
<h2>Where the update goes</h2><div id="phases"></div><p>Separate CUDA Graph capture with event boundaries. Medians in milliseconds, excluding input copy and metric clones.</p></section>
<section id="fixed" hidden>
<h2>Change evaluation precision on fixed weights</h2>
<p>All eight combinations of QK, V and O. SiTU stays in its training precision. Each row averages the last five evaluations. The differences are relative to using MXFP8 for all three projection groups.</p>
<label>Trained with <select id="trained"></select></label>
<label>Seed <select id="fixedSeed"><option value="">Both</option><option>713</option><option>714</option></select></label>
<div id="maskTable"></div>
<h2>Projection error against BF16</h2>
<p>Step 3,000. Each comparison uses the same input and weights. Relative RMS measures error magnitude. Cosine measures direction. Q and K after normalization are measured before RoPE.</p>
<label>Blocks <select id="depth"><option>1-16</option><option>1-4</option><option>5-12</option><option>13-16</option></select></label>
<div id="localTable"></div>
</section>
<script>
const [rows,times,phases,summary,readouts,local]=DATA;
const el=k=>document.getElementById(k),val=k=>el(k).value;
const seeds=['713','714','715','716'], names={pre:'NVFP4',mx:'MXFP8',nv_proj:'NVFP4 projections',nv_situ:'NVFP4 SiTU',nv_qkv:'NVFP4 SiTU + QKV',nv_o:'NVFP4 SiTU + O'};
const fmt=x=>(+x).toFixed(3),mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const tab=(id,title,cells)=>el(id).innerHTML='<table><tr>'+title.map(t=>'<th>'+t+'</th>').join('')+'</tr>'+cells.map(r=>'<tr>'+r.map(t=>'<td>'+t+'</td>').join('')+'</tr>').join('')+'</table>';
if(readouts){
 el('fixed').hidden=false;
 for(const arm of new Set(readouts.map(r=>r.trained)))el('trained').add(new Option(names[arm],arm));
}
function fixed(){
 const keep=r=>r.trained===val('trained')&&(!val('fixedSeed')||r.seed===val('fixedSeed'));
 const subset=readouts.filter(keep),layer=local.filter(r=>keep(r)&&r.layers===val('depth'));
 const avg=(mask,m)=>mean(subset.filter(r=>r.metric===m).map(r=>+r[mask]));
 const label=c=>c==='m'?'MXFP8':'NVFP4';
 tab('maskTable',['QK','V','O','Loss','Δ loss','Accuracy','Δ pp'],Object.keys(subset[0]).filter(k=>/^[mn]{3}$/.test(k)).map(mask=>{
  const loss=avg(mask,'loss'),acc=avg(mask,'accuracy');
  return [...mask.split('').map(label),loss.toFixed(5),(loss-avg('mmm','loss')).toFixed(5),fmt(100*acc)+'%',fmt(100*(acc-avg('mmm','accuracy')))];
 }));
 tab('localTable',['Signal','MX error','NV error','MX cosine','NV cosine'],['Q','Q_norm','K','K_norm','V','O'].map(part=>{
  const value=(mode,m)=>mean(layer.filter(r=>r.mode===mode&&r.part===part).map(r=>+r[m]));
  return [part.replace('_norm',' after norm'),...['m','n'].map(t=>fmt(100*value(t,'relative_rms'))+'%'),...['m','n'].map(t=>value(t,'cosine').toFixed(5))];
 }));
}
for(const a of new Set(times.map(t=>t.arm)))el('arm').add(new Option(names[a],a));
for(const r of summary)el('reference').add(new Option(names[r.arm],r.arm));
tab('scores',['QKV','O','SiTU','Loss','BF16 loss','Accuracy','Peak MiB','GPU 0','GPU 1'],summary.map(r=>{
 const a=r.arm, speed=a==='mx'?[1,1]:times.filter(t=>t.arm===a).map(t=>+t.speed);
 return [['pre','nv_proj','nv_qkv'].includes(a)?'NVFP4':'MXFP8',['pre','nv_proj','nv_o'].includes(a)?'NVFP4':'MXFP8',
  ['pre','nv_situ','nv_qkv','nv_o'].includes(a)?'NVFP4':'MXFP8',
  (+r.late_native_loss).toFixed(5),(+r.late_common_loss).toFixed(5),fmt(100*r.late_native_accuracy)+'%',
  Math.round(+r.peak_mib),...speed.map(x=>fmt(x)+'×')];
}));
function render(){
 if(readouts)fixed();
 const arm=val('arm'),metric=val('metric'),diff=el('diff').checked,axis=val('axis'),pct=metric.endsWith('accuracy'),lo=+val('range');
 for(const option of el('reference').options)option.disabled=option.value===arm;
 if(val('reference')===arm)el('reference').value='mx';
 const baseline=val('reference');
 const selected=seeds.filter(s=>!val('seed')||s===val('seed'));
 const tt=times.filter(r=>r.arm===arm);
 const stats=selected.map(s=>tt.find(t=>(+t.seed%2)===(+s%2)));
 const baseSpeed=t=>baseline==='mx'?1:+times.find(r=>r.arm===baseline&&r.seed===t.seed).speed;
 const span=stats.map(t=>axis==='step'?[1,1]:[+t.mx_p50/(1000*baseSpeed(t)),+t.mx_p50/(1000*t.speed)]);
 const start=Math.max(...span.flat())*lo,end=Math.min(...span.flat())*3000;
 const series=(s,a)=>rows.filter(r=>r.seed===s&&r.arm===a).map(r=>Number(r[metric])*(pct?100:1));
 const sample=(values,t)=>{const z=Math.min(25,Math.max(0,t/100-5)),i=Math.floor(z);return values[i]+(z-i)*(values[Math.min(25,i+1)]-values[i])};
 const lines=[];
 for(const [j,s] of selected.entries()){
  const ref=series(s,baseline),cand=series(s,arm),points=[[],[]];
  for(let i=0;i<=100;i++){
   const x=start+(end-start)*i/100;
   const a=sample(ref,x/span[j][0]),b=sample(cand,x/span[j][1]);
   points[0].push(a);points[1].push(diff?b-a:b)
  }
  if(!diff)lines.push([s,'#275b9a',points[0]]);
  lines.push([s,'#ad4417',points[1]])
 }
 const ys=lines.flatMap(r=>r[2]);if(diff)ys.push(0);
 const min=Math.min(...ys),max=Math.max(...ys),Y=v=>268-240*(v-min)/(max-min),X=i=>81+8*i;
 let svg='<svg viewBox="0 0 946 328" role="img" aria-label="Held-out trajectory">';
 for(let i=0;i<=4;i++){
  const v=min+(max-min)*i/4;
  svg+='<path d="M81 '+Y(v)+'h800" stroke="#dbe3eb"/><text x="3" y="'+(Y(v)+5)+'">'+v.toFixed(pct?2:4)+'</text>';
  svg+='<text x="'+X(25*i)+'" y="294" text-anchor="middle">'+(start+(end-start)*i/4).toFixed(axis==='step'?0:1)+'</text>'
 }
 if(diff)svg+='<path d="M81 '+Y(0)+'h800" stroke="#30445b"/>';
 function draw(label,color,line,width,opacity){
  svg+='<polyline points="'+line.map((y,i)=>X(i)+','+Y(y)).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="'+width+'" opacity="'+opacity+'" stroke-linejoin="round"><title>'+label+' · end '+line[100].toFixed(5)+'</title></polyline>'
 }
 for(const [s,color,line] of lines)draw('Seed '+s,color,line,1.5,.4);
 for(const color of new Set(lines.map(r=>r[1]))){
  const cohort=lines.filter(r=>r[1]===color);
  draw('Mean',color,cohort[0][2].map((_,i)=>mean(cohort.map(r=>r[2][i]))),3,1)
 }
 el('chart').innerHTML=svg+'<text x="420" y="321">'+(axis==='step'?'Optimizer updates':'Training seconds')+'</text></svg>';
 el('description').innerHTML='<b class="test">'+names[arm]+'</b> '+(diff?'minus':'and')+' <b class="ref">'+names[baseline]+'</b>. '+(diff?'Mean difference at right edge '+mean(lines.map(r=>r[2][100])).toFixed(5)+(pct?' pp. Higher favors the candidate.':' nats. Lower favors the candidate.'):'');
 tab('timings',['GPU','MX p50','Candidate p50','MX p99','Candidate p99','Speedup'],tt.map(t=>[+t.seed-713,...['mx_p50','candidate_p50','mx_p99','candidate_p99'].map(k=>fmt(t[k])+' ms'),fmt(t.speed)+'×']));
 const keys=['forward','backward','master_grads','clip','muon','adam','refresh'];
 tab('phases',['GPU / recipe','Forward','Backward','Grad cast','Clip','Muon','AdamW','Refresh'],phases.filter(r=>r.pair===arm).map(r=>[(+r.seed-713)+' / '+names[r.arm],...keys.map(k=>fmt(r[k]))]));
}
document.querySelectorAll('select,input').forEach(n=>n.onchange=render);
render()
</script></html>"""


def build(root, *, fixed=False):
    tables = []
    for name in ("windows", "timings", "phases", "summary"):
        with (root / (name + ".csv")).open() as f:
            tables.append(list(csv.DictReader(f)))
    if not tables[1] or len(tables[2]) != 2 * len(tables[1]):
        raise ValueError("Incomplete timings")
    for r in tables[3]:
        arm = r["arm"]
        if arm != "mx" and [t["seed"] for t in tables[1] if t["arm"] == arm] != [
            "713",
            "714",
        ]:
            raise ValueError("Expected paired timings on both boards")
        for seed in range(713, 717):
            steps = [
                int(t["step"])
                for t in tables[0]
                if t["arm"] == arm and int(t["seed"]) == seed
            ]
            if steps != list(range(500, 3001, 100)):
                raise ValueError("Missing or unordered training windows")
    if fixed:
        for name in ("readout_scores", "local"):
            with (root / (name + ".csv")).open() as f:
                tables.append(list(csv.DictReader(f)))
    (root / "index.html").write_text(
        HTML.replace(
            "DATA", json.dumps(tables, separators=(",", ":")).replace("<", "\\u003c")
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("docs/nvfp4_goal/tail/precision"))
    build(p.parse_args().root)
