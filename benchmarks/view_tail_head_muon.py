"""Build the offline explorer from the paired head-wise Muon audit."""

from pathlib import Path

from .tail_charts import SCRIPT, STYLE, publish, rows

PAGE = (
    """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RTX · Head-wise Muon</title>
"""
    + STYLE
    + """
<h1>How does splitting QKV change learning?</h1>
<p>RTX 5090 · 16 blocks · D512 · 8 heads · 12.288M byte targets per run · 5 Newton–Schulz iterations</p>
<label>Seed <select id="seed"><option value="">All four</option><option>713</option><option>714</option><option>715</option><option>716</option></select></label>
<section>
<h2>Validation at matched tokens</h2>
<p>Head-wise Muon splits each Q, K and V matrix into eight independent blocks. All runs keep O whole, BF16 causal attention, RMS prenorm, QK norm and FP32 RoPE. Projection precision applies to both passes.</p>
<label>Readout <select id="eval"><option value="native">Native</option><option value="common">Common BF16</option></select></label>
<label>Five scores ending at <select id="step"></select></label>
<div id="scores"></div>
<p>Changes are head-wise minus whole. Lower loss and higher accuracy are better. The NVFP4 SiTU arms share rounding draws across projection choices.</p>
<label>Chart <select id="effect"><option value="split">Loss change from splitting</option><option value="gap">NVFP4 projection penalty with NVFP4 SiTU</option><option value="full">All-NVFP4 minus all-MXFP8 loss</option></select></label>
<div id="trend"></div>
<small>Horizontal axis shows training updates. Each point averages five observations, spaced by 100 updates, on the same 65,536 held-out targets.</small>
</section>
<section>
<h2>How much gradient error reaches Muon?</h2>
<p>One hypothetical next update at the final weights of each head-wise run. Compare to BF16 gradients with identical incoming derivatives, clipping and momentum. Each boundary choice has its own BF16-gradient reference.</p>
<label>Trained weights <select id="arm"><option value="head_nv">NVFP4</option><option value="head_mx">MXFP8 projections, NVFP4 SiTU</option><option value="head_full_mx">MXFP8</option></select></label>
<label>Test dW <select id="mode"><option value="nv">NVFP4</option><option value="mx">MXFP8</option></select></label>
<label>Projection <select id="part"><option>Q</option><option>K</option><option>V</option></select></label>
<div id="probe"></div>
<div id="layers"></div>
<small>Horizontal axis shows block number. Relative errors use each head’s L2 norm. RMS is measured before LR and weight decay. CV measures dispersion of RMS across the eight heads in each block. The hybrid schedule is evaluated offline only.</small>
</section>
<script>
const [windows,blocks]=DATA
"""
    + SCRIPT
    + """function render(){
 const selected=r=>!v('seed')||r.seed===v('seed'),w=windows.filter(selected)
 const val=(a,s,m='loss')=>avg(w.filter(r=>+r.step===s&&r.arm===a).map(r=>r[v('eval')+'_'+m]))
 const pairs=[['MXFP8','MXFP8','mx','head_full_mx'],['NVFP4','MXFP8','whole_mx','head_mx'],['NVFP4','NVFP4','whole_nv','head_nv']]
 const t=+v('step')
 table('scores',['SiTU','QKV + O','Whole loss','Head loss','Δ loss','Whole acc.','Head acc.'],pairs.map(([mlp,pr,a,b])=>[mlp,pr,fmt(val(a,t)),fmt(val(b,t)),fmt(val(b,t)-val(a,t)),pct(val(a,t,'accuracy')),pct(val(b,t,'accuracy'))]))
 const series=v('effect')==='split'?pairs.map(([m,p,a,b])=>[m+' SiTU / '+p+' proj.',a,b]):[['Whole',v('effect')==='gap'?'whole_mx':'mx','whole_nv'],['Head-wise',v('effect')==='gap'?'head_mx':'head_full_mx','head_nv']]
 chart('trend',steps,series.map(([name,a,b])=>[name,steps.map(s=>val(b,s)-val(a,s))]),steps.indexOf(t),fmt)
 const rows=blocks.filter(r=>selected(r)&&r.arm===v('arm')&&r.part===v('part'))
 const get=(k,i=0)=>avg(rows.filter(r=>!i||+r.block===i).map(r=>r[k]))
 const kinds=[['Whole','whole'],['Head-wise','head']]
 if(v('arm')==='head_full_mx')kinds.push(['Whole 8+2','hybrid_whole'],['Head-wise 8+2','hybrid_head'])
 const mode=v('mode')
 table('probe',['Update','dW error','Update error','Cosine','RMS','CV'],kinds.map(([label,k])=>{
  const x=k+'_'+mode+'_'
  return [label,pct(get(mode+'_dw')),pct(get(x+'error')),fmt(get(x+'cosine')),fmt(get(x+'rms')),pct(get(x+'rms_cv'))]
 }))
 chart('layers',layers,kinds.map(([label,k])=>[label,layers.map(i=>get(k+'_'+mode+'_error',i))]),-1,pct)
}
document.querySelectorAll('select').forEach(x=>x.onchange=render)
render()
</script></html>"""
)


def build(dest: Path):
    data = [
        rows(dest, "windows", 624),
        rows(dest, "blocks", 384) + rows(dest, "hybrid_blocks", 192),
    ]
    publish(dest, PAGE, data)
