"""Explore paired hybrid and scale-matched training windows without a web server."""

from .tail_charts import SCRIPT, STYLE, publish, rows

PAGE = (
    """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · Training with 8+2 Muon</title>
"""
    + STYLE
    + """
<h1>Does the hybrid update help NVFP4?</h1>
<p>16 blocks · D512 · 8 heads · 12.288M byte targets · 4 paired seeds · two RTX 5090s</p>
<p>Only the QKV optimizer changes in blocks 2–16. The first block stays at five iterations. All recipes use per-head QKV, whole O and separate gate and up. Each precision covers projections and SiTU in both passes. Attention uses BF16.</p>
<label>Seed <select id="seed"><option value="">All four</option><option>713</option><option>714</option><option>715</option><option>716</option></select></label>
<label>Readout <select id="eval"><option value="native">Native</option><option value="common">Common BF16</option></select></label>
<label>Five evaluations ending at <select id="step"></select></label>
<section><h2>Held-out scores</h2>
<div id="scores"></div>
<small>Each evaluation uses 65,536 disjoint targets. The accuracy change is NVFP4 minus MXFP8 in percentage points.</small>
</section>
<section><h2>How the effect changes over training</h2>
<label>Loss comparison <select id="effect">
<option value="nv">NVFP4 change vs five</option>
<option value="mx">MXFP8 change vs five</option>
<option value="gap">NVFP4 minus MXFP8</option>
<option value="scale">Raw minus matched</option>
<option value="interaction">Change in precision gap versus five</option>
</select></label>
<div id="trend"></div>
<small>The horizontal axis shows optimizer updates. Each point averages five consecutive observations. Negative values favor the first recipe in each comparison. Hover over any point to see its value.</small></section>
<section><h2>Applied direction and scale</h2>
<p>Each head uses its own fifth iterate as reference on that same step. The matched recipe restores the norm of this iterate after the extra five iterations. These statistics cover all 3,000 training updates and follow the seed selector only.</p>
<div id="audit"></div>
<small>RMS includes AdamW matching before learning rate and weight decay. The last column averages absolute relative changes in RMS across individual heads and steps. Cosine compares the applied update with the fifth iterate.</small>
</section>
<script>
const [windows,updates]=DATA
"""
    + SCRIPT
    + """
const labels={five:'Five',raw:'8+2 raw',matched:'8+2 matched'}
function render(){
 const selected=r=>!v('seed')||r.seed===v('seed'),w=windows.filter(selected)
 const val=(a,s,m='loss')=>avg(w.filter(r=>+r.step===s&&r.arm===a).map(r=>r[v('eval')+'_'+m]))
 const t=+v('step'),gap=(m,s)=>val('nv_'+m,s)-val('mx_'+m,s)
 table('scores',['Policy','MXFP8 loss','NVFP4 loss','Loss gap','MXFP8 acc.','NVFP4 acc.','Δ pp'],Object.keys(labels).map(m=>{
   const mx=val('mx_'+m,t,'accuracy'),nv=val('nv_'+m,t,'accuracy')
   return [labels[m],fmt(val('mx_'+m,t)),fmt(val('nv_'+m,t)),fmt(gap(m,t)),pct(mx),pct(nv),((nv-mx)*100).toFixed(3)]
 }))
 const choice=v('effect'), lines=[]
 if(choice==='scale'){
   for(const a of ['nv','mx'])lines.push([a==='nv'?'NVFP4':'MXFP8',steps.map(s=>val(a+'_raw',s)-val(a+'_matched',s))])
 } else {
   for(const m of Object.keys(labels)){
     if(m==='five'&&choice!=='gap')continue
     lines.push([labels[m],steps.map(s=>choice==='gap'?gap(m,s):choice==='interaction'?gap(m,s)-gap('five',s):val(choice+'_'+m,s)-val(choice+'_five',s))])
   }
 }
 chart('trend',steps,lines,steps.indexOf(t),fmt)
 const summary=[]
 for(const a of ['nv','mx'])for(const m of ['raw','matched']){
   const subset=updates.filter(r=>selected(r)&&r.arm===a+'_'+m)
   const metric=k=>avg(subset.map(r=>r[k]))
   summary.push([(a==='nv'?'NVFP4':'MXFP8')+' · '+labels[m],fmt(metric('five_rms')),fmt(metric('raw_rms')),fmt(metric('applied_rms')),fmt(metric('cosine')),(100*metric('mean_shift')).toFixed(4)+'%'])
 }
 table('audit',['Recipe','Five RMS','Raw RMS','Applied RMS','Cosine','Mean |Δ|'],summary)
}
document.querySelectorAll('select').forEach(x=>x.onchange=render)
render()
</script></html>"""
)


def build(dest):
    publish(dest, PAGE, [rows(dest, "windows", 624), rows(dest, "updates", 16)])
