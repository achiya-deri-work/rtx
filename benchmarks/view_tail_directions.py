"""Single-file browser for the projection direction and attention readouts."""

import csv
import json
from pathlib import Path

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · projection precision and learning</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;background:#f3f6f8;color:#183047;max-width:1040px;padding:1em;margin:auto}
section{background:white;border:1px solid #dce2e8;border-radius:12px;padding:1em;margin:1em 0;overflow:auto}
h1,h2{letter-spacing:-.03em;margin:.15em 0}label{display:inline-block;padding:5px 12px 5px 0}
table{width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;border-collapse:collapse}
td,th{text-align:right;border-bottom:1px solid #dce2e8;padding:.45em}td:first-child,th:first-child{text-align:left}
th{font-weight:550}select{font:inherit;padding:.25em;border-radius:5px}svg{min-width:650px;width:100%;font-size:13px}small{color:#475d70}
</style>
<h1>What changes when projections use NVFP4?</h1>
<p>16 blocks · 4,096 training targets per update · 3,000 updates · Muon + AdamW · 65,536 held-out targets</p>
<section>
<h2>Training on matched tokens</h2>
<p>QKV and O change together. Gate, up and down use the same precision in both directions. Attention stays BF16 throughout training, with RMS prenorm, QK norm and FP32 RoPE.</p>
<label>Random draws <select id="stream"><option value="aligned">Aligned for NVFP4 MLP</option><option value="native">Native</option></select></label>
<label>Evaluation <select id="eval"><option value="native">Native</option><option value="common">Common BF16</option></select></label>
<label>Seed <select id="seed"><option value="">All four</option><option>713</option><option>714</option><option>715</option><option>716</option></select></label>
<label>End update <select id="end"></select></label>
<div id="training"></div>
<small>Five evaluations ending at the selected update. In aligned mode MXFP8 projection backward consumes the same random budget as NVFP4. The all-MXFP8 row is a separate control.</small>
<h2>Projection loss contribution</h2>
<p>Difference from MXFP8 projections with NVFP4 gate, up and down. Each direction averages its effect across both settings of the other direction. Lower is better.</p>
<div id="legend"></div><div id="curves"></div>
</section>
<section><h2>Changing just the attention core at evaluation</h2>
<p>Final five held-out evaluations on the same trained weights. All rows use aligned MXFP8 projection backward during training. The MLP stays NVFP4. The last column shows MXFP8 attention loss minus BF16 attention loss.</p>
<div id="core"></div></section>
<section><h2>Gradient error on trained weights</h2>
<p>Same inputs and upstream gradients from a common BF16 run. The four 4,096-target batches can be compared separately or summed in FP32 before measuring weight gradient error.</p>
<label>Training projection forward <select id="recipe"><option value="sync_mx">MXFP8</option><option value="sync_fwd">NVFP4</option></select></label>
<div id="grad"></div><small>Before clipping and Muon. The QKV input gradient combines all three branches.</small></section>
<script>
const [windows,effects,attention,gradients]=DATA
const el=id=>document.getElementById(id),v=id=>el(id).value,avg=a=>a.reduce((s,x)=>s+Number(x),0)/a.length
const tab=(id,cols,rows)=>el(id).innerHTML='<table><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</table>'
const steps=Array.from({length:26},(_,i)=>500+i*100)
for (const s of [...steps].reverse())el('end').add(new Option(s,String(s)))
const fmt=x=>x.toFixed(5),pct=x=>(100*x).toFixed(3)+'%'
function render(){
 const synced=v('stream')==='aligned',selected=r=>!v('seed')||r.seed===v('seed'),pick=r=>selected(r)&&r.step===v('end')
 const stream=windows.filter(pick),m=v('eval')
 const metric=(a,k)=>avg(stream.filter(r=>r.arm===a).map(r=>r[m+'_'+k]))
 const arms=[['mx','MXFP8','MXFP8','MXFP8'],[synced?'sync_mx':'nv_situ','NVFP4','MXFP8','MXFP8'],[synced?'sync_fwd':'nv_fwd','NVFP4','NVFP4','MXFP8'],['nv_bwd','NVFP4','MXFP8','NVFP4'],['pre','NVFP4','NVFP4','NVFP4']]
 tab('training',['Gate / up / down','QKV + O fwd','QKV + O bwd','Loss','Accuracy','Δ loss vs first'],arms.map(([a,...labels])=>[...labels,fmt(metric(a,'loss')),pct(metric(a,'accuracy')),fmt(metric(a,'loss')-metric('mx','loss'))]))
 const rows=effects.filter(r=>selected(r)&&r.stream===v('stream')&&r.metric===m+'_loss')
 const lines=[['forward_mean','Forward','#005490'],['backward_mean','Backward','#c24a1a'],['combined','Both','#00806c']].map(([k,title,c])=>[steps.map(s=>avg(rows.filter(r=>+r.step===s).map(r=>r[k]))),title,c])
 const vals=lines.flatMap(l=>l[0]),lo=Math.min(0,...vals),hi=Math.max(0,...vals),X=i=>86+i*33,Y=t=>246-218*(t-lo)/(hi-lo)
 let svg='<svg viewBox="0 0 950 292" role="img" aria-label="Changes in validation loss by optimizer update">'
 for(let j=0;j<=4;j++){
   let a=lo+(hi-lo)*j/4
   svg+='<path d="M86 '+Y(a)+'h825" stroke="#dde5ed"/><text x="6" y="'+(Y(a)+5)+'">'+fmt(a)+'</text>'
 }
 for(let i=0;i<26;i+=5)svg+='<text x="'+X(i)+'" y="270" text-anchor="middle">'+steps[i]+'</text>'
 svg+='<path d="M86 '+Y(0)+'h825 M'+X(steps.indexOf(+v('end')))+' 28v218" stroke="#96a9bc"/>'
 for(const [arr,title,c] of lines)svg+='<polyline points="'+arr.map((a,i)=>X(i)+','+Y(a)).join(' ')+'" stroke="'+c+'" fill="none" stroke-width="2.5"><title>'+title+'</title></polyline>'
 el('legend').innerHTML=lines.map(([a,t,c])=>'<strong style="color:'+c+'">'+t+' '+fmt(a[steps.indexOf(+v('end'))])+'</strong>').join(' &nbsp; ')
 el('curves').innerHTML=svg+'</svg>'
 const scores=[]
 for(const arm of ['sync_mx','sync_fwd'])for(const mode of ['mx','nv']){
   const obs=attention.filter(r=>selected(r)&&r.arm===arm&&r.metric==='loss')
   const score=k=>avg(obs.map(r=>r[mode+'_'+k])),b=score('bf16'),a=score('mx')
   scores.push([arm==='sync_mx'?'MXFP8':'NVFP4',mode==='mx'?'MXFP8':'NVFP4',fmt(b),fmt(a),fmt(a-b)])
 }
 tab('core',['Trained fwd','Eval fwd','BF16 core','MXFP8 core','Δ loss'],scores)
 const summary=[]
 for(const [part,signal] of [['QKV','dx'],['O','dx'],...['Q','K','V','O'].flatMap(p=>[[p,'dw'],[p,'dw_sum4']])]){
  const obs=gradients.filter(r=>selected(r)&&r.arm===v('recipe')&&r.part===part&&r.signal===signal)
  const score=(a,k)=>avg(obs.filter(r=>r.mode===a).map(r=>r[k]))
  summary.push([part+' '+({dx:'dX',dw:'dW',dw_sum4:'dW summed'})[signal],...['mx','nv'].map(a=>pct(score(a,'relative_rms'))),...['mx','nv'].map(a=>fmt(score(a,'cosine')))])
 }
 tab('grad',['Gradient','MXFP8 error','NVFP4 error','MXFP8 cosine','NVFP4 cosine'],summary)
}
document.querySelectorAll('select').forEach(s=>s.onchange=render)
render()
</script></html>"""


def build(dest: Path):
    data = []
    for name, n in (
        ("windows", 7 * 4 * 26),
        ("effects", 2 * 4 * 4 * 26),
        ("attention_seeds", 16),
        ("gradient_seeds", 160),
    ):
        with (dest / f"{name}.csv").open() as f:
            table = list(csv.DictReader(f))
        if len(table) != n:
            raise ValueError("Incomplete " + name)
        data.append(table)
    (dest / "index.html").write_text(
        PAGE.replace(
            "DATA", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        )
    )
