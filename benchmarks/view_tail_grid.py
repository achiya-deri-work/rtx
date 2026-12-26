"""Render the audited CSV summaries into an offline interactive comparison."""

import argparse
import csv
import json
from pathlib import Path

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NVFP4 · Last-four precision</title>
<style>
body{font:16px system-ui;color:#183044;background:#f4f6fa;max-width:1020px;margin:2em auto;padding:0 1em}
section{background:white;border:1px solid #dae0ea;border-radius:14px;padding:1.2em;margin:1em 0;overflow:auto}
h1,h2{margin:0 0 .4em;letter-spacing:-.03em}small,p{line-height:1.5}
table{width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse}
td,th{padding:.55em;text-align:right;border-bottom:1px solid #dde6ec}td:first-child,th:first-child{text-align:left}
select{font:inherit;padding:.2em;border-radius:.35em;color:inherit}svg{width:100%;min-width:560px;font-size:13px}label{display:inline-block;margin-right:.8em}
</style>
<h1>Which projections need extra precision?</h1>
<p>NVFP4 SiTU · RMS prenorm and QK norm · Muon · 512-token sequences. Lower loss is better. Negative changes favor an upgrade. All scores use held-out data.</p>
<section><h2>Does a higher-precision tail help as training progresses?</h2>
<label>Run <select id="longseed"><option value="">Two-seed mean</option><option>713</option><option>714</option></select></label>
<label>Readout <select id="read"><option value="native_loss">Native</option><option value="common_loss">Common BF16</option></select></label>
<p>Change in loss from upgrading V, O and down to MXFP8 in the final four blocks. Each line uses its own unprotected control. 16 blocks, 4,096 targets per update, five-evaluation averages.</p>
<b style="color:#167668">4/6</b> · <b style="color:#a84917">/6 only</b>
<div id="chart"></div></section>
<section><h2>Short training comparison</h2>
<label>Run <select id="seed"><option value="">Two-seed mean</option><option>711</option><option>712</option></select></label>
<label>Targets <select id="targets"><option value="4096000">4.096M</option><option value="2048000">2.048M</option></select></label>
<p>Native loss changes. The interaction subtracts the /6 tail effect from the 4/6 tail effect. Negative values indicate more benefit from the MXFP8 tail under 4/6.</p><div id="effects"></div>
<p>Each cell below changes only the indicated forward projections versus NVFP4 with 4/6, at 4,096 targets per update. D means SiTU down.</p><div id="pairs"></div></section>
<section><h2>How much error survives routed combination?</h2>
<label>Optimizer <select id="opt"><option value="muon">Muon</option><option value="adamw">AdamW</option></select></label>
<label>Layer <select id="layer"><option value="all">All six</option><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option><option>6</option></select></label>
<p>82M MoE, three trained checkpoints per optimizer. Keep the largest weights from the actual four assignments, then renormalize. The shared expert is excluded. Error power divided by its diagonal term measures how much the errors reinforce.</p><div id="err"></div></section>
<script>
const [long,short,pairs,experts]=DATA
const el=id=>document.getElementById(id),val=id=>el(id).value
const avg=(rows,key)=>rows.reduce((a,r)=>a+Number(r[key]),0)/rows.length
const fmt=x=>(x>0?'+':'')+x.toFixed(5)
const table=(id,headers,rows)=>el(id).innerHTML='<table><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>'
function render(){
 const select=(r,id)=>!val(id)||r.seed===val(id)
 const subset=long.filter(r=>r.metric===val('read')&&select(r,'longseed'))
 const steps=Array.from(new Set(subset.map(r=>Number(r.update))))
 const X=i=>80+i*805/(steps.length-1)
 const lines=['tail_46','tail_6'].map(k=>steps.map(n=>avg(subset.filter(r=>+r.update===n),k)))
 const lim=Math.ceil(Math.max(...lines.flat().map(Math.abs))*1000)/1000
 const Y=v=>120-v*96/lim
 let svg='<svg viewBox="0 0 930 275" role="img" aria-label="Difference in loss by training step">'
 for(const y of [-lim,0,lim]) svg+='<path d="M80 '+Y(y)+'h805" stroke="'+(y?'#e6ebef':'#8293a4')+'"/><text x="4" y="'+(Y(y)+4)+'">'+fmt(y)+'</text>'
 steps.forEach((n,i)=>{if(n%500===0)svg+='<text text-anchor="middle" x="'+X(i)+'" y="244">'+n+'</text>'})
 lines.forEach((points,j)=>{
  const c=['#167668','#a84917'][j]
  svg+='<polyline points="'+points.map((v,i)=>X(i)+','+Y(v)).join(' ')+'" stroke="'+c+'" stroke-width="2.5" fill="none"/>'
  points.forEach((v,i)=>svg+='<circle cx="'+X(i)+'" cy="'+Y(v)+'" r="3" fill="'+c+'"><title>Update '+steps[i]+' · '+fmt(v)+'</title></circle>')
 })
 el('chart').innerHTML=svg+'<text x="450" y="270">Optimizer update</text></svg>'
 const keep=r=>select(r,'seed')&&r.targets===val('targets')
 const effects=[],roles=[]
 for(const d of [8,16]){
  for(const b of [8,16]){
   const rs=short.filter(r=>keep(r)&&+r.depth===d&&+r.batch===b&&r.metric==='native_loss')
   effects.push([d,b*512,...['scale_pre','tail_6','tail_46','interaction'].map(k=>fmt(avg(rs,k)))])
  }
  for(const f of ['mx','bf16'])roles.push([d,f==='mx'?'MXFP8':'BF16',...['vo','vd','od','vod'].map(k=>fmt(avg(pairs.filter(r=>keep(r)&&+r.depth===d&&r.scale==='46'&&+r.batch===8&&r.arm===f+'_'+k+'4'),'delta_native_loss')))])
 }
 table('effects',['Blocks','Targets/step','4/6 alone','Tail on /6','Tail on 4/6','Interaction'],effects)
 table('pairs',['Blocks','Precision','V + O','V + D','O + D','V + O + D'],roles)
 const er=experts.filter(r=>r.opt===val('opt')&&r.layer===val('layer'))
 table('err',['Retained','Variance vs one','Relative RMS','Error / diagonal'],[1,2,3,4].map(k=>{
  const rows=er.filter(r=>+r.k===k)
  const ratio=rows.map(r=>Number(r.noise_var)/Number(er.find(t=>t.seed===r.seed&&t.k==='1').noise_var))
  return [k,(100*ratio.reduce((a,b)=>a+b,0)/rows.length).toFixed(1)+'%',(100*avg(rows,'relative_rms')).toFixed(2)+'%',avg(rows,'noise_ratio').toFixed(3)]
 }))
}
document.querySelectorAll('select').forEach(e=>e.onchange=render)
render()
</script></html>"""


def build(root):
    data = []
    for file in (
        "long-six/interaction.csv",
        "interaction.csv",
        "paired.csv",
        "experts/summary.csv",
    ):
        with (root / file).open() as f:
            data.append(list(csv.DictReader(f)))
    if list(map(len, data)) != [156, 48, 120, 168]:
        raise ValueError([len(d) for d in data])
    (root / "index.html").write_text(
        PAGE.replace(
            "DATA", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("docs/nvfp4_goal/tail/grid"))
    build(p.parse_args().root)
