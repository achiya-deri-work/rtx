"""Build the offline matched-update and SiTU learning explorer."""

from pathlib import Path

from .tail_charts import SCRIPT, STYLE, publish, rows

PAGE = (
    """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RTX · NVFP4 update sensitivity</title>
"""
    + STYLE
    + """
<style>
h1{font-size:clamp(26px,4vw,40px)}td:nth-child(2){font-weight:600}
a{color:#005981}thead{background:#f2f7fb}
</style>
<small>RTX &nbsp; / &nbsp; D512 &nbsp; / &nbsp; 16 blocks &nbsp; / &nbsp; Five-step per-head Muon</small>
<h1>Which precision changes improve learning?</h1>
<p>Four seeds on two RTX 5090s. Each replay starts with the same weights, optimizer and random stream as its control. Negative loss changes favor the BF16 substitution.</p>
<section>
<h2>One optimizer step</h2>
<label>After update <select id="at"><option>500</option><option>1500</option><option>2800</option></select></label>
<label>Replace <select id="mode"><option value="fwd">Forward</option><option value="dx">Input gradient</option><option value="dw" selected>Weight gradients</option></select></label>
<div id="forest"></div>
<p><strong style="color:#006495">● Measured</strong><strong style="color:#b84714">◆ Predicted from the gradient</strong>Lines show exploratory 95% intervals over four seeds.</p>
<small>All changes are in millionths of a nat per byte. Each estimate averages four training batches and two rounding streams per seed. The probe uses four fresh batches in common BF16. Compare split QKV dX to the control with the same partial sums.</small>
<div id="probes"></div>
<small>Sign agreement uses all 32 paired steps. Draw SD estimates variation from changing the rounding stream. The last row changes both passes of all hidden linears for comparison.</small>
</section>
<section>
<h2>Does the SiTU weight-gradient effect persist?</h2>
<p>Full runs keep the NVFP4 forward and input gradient. Only the SiTU gate, up and down weight gradients come from a BF16 recomputation.</p>
<label>Seed <select id="seed"><option value="">All four</option><option>713</option><option>714</option><option>715</option><option>716</option></select></label>
<label>Readout <select id="eval"><option value="native">Native</option><option value="common">Common BF16</option></select></label>
<label>Through update <select id="step"></select></label>
<div id="trend"></div>
<small>Loss differences in nats per byte against the MXFP8 training reference. Each point averages the last five held-out evaluations. The reference uses its own rounding budget.</small>
<div id="learning"></div>
</section>
<p><a href="README.md">Experiment design</a> · <a href="summary.csv">Replay statistics</a> · <a href="../situ_dw/means.csv">Paired training differences</a></p>
<script>
const [summary,prediction,windows]=DATA
"""
    + SCRIPT
    + """
function draw(){
 const labels=[['v','V'],['o','O'],['vo','V + O'],['qk','Q + K'],['proj','All projections'],['situ','SiTU'],['all','All linears'],['all_both','Both passes']]
 const data=labels.map(([k,name])=>{
   let id=k==='all_both'?k:k+'_'+v('mode')
   const find=a=>a.find(r=>r.case===id&&r.step===v('at'))
   return {...find(summary),...find(prediction),name}
 })
 const micro=x=>(1e6*x).toFixed(1)
 const cap=Math.max(...data.flatMap(r=>[Math.abs(+r.lo),Math.abs(+r.hi),Math.abs(+r.linear)]))*1.06
 const X=x=>540+x*363/cap
 let svg='<svg viewBox="0 0 945 326" role="img" aria-label="Measured and predicted loss changes">'
 for(let i=-2;i<=2;i++){
   let t=i*cap/2,x=X(t)
   svg+='<path d="M'+x+' 6v284" stroke="'+(i?'#e0e7ef':'#73849a')+'"/><text x="'+x+'" y="311" text-anchor="middle">'+micro(t)+'</text>'
 }
 data.forEach((r,i)=>{
  const y=23+i*35
  svg+='<text x="8" y="'+(y+4)+'">'+r.name+'</text><path d="M'+X(+r.lo)+' '+y+' H'+X(+r.hi)+'" stroke="#639cbd" stroke-width="3"/><circle cx="'+X(+r.actual)+'" cy="'+y+'" r="6" fill="#006495"><title>'+micro(r.actual)+'</title></circle>'
  svg+='<path d="M'+X(+r.linear)+' '+(y-5)+'l5 5 -5 5 -5 -5z" fill="#b84714"><title>'+micro(r.linear)+'</title></path>'
 })
 el('forest').innerHTML=svg+'</svg>'
 table('probes',['Path','Measured','Predicted','Seeds better','Sign agreement','Draw SD'],data.map(r=>[r.name,micro(r.actual),micro(r.linear),r.lower+'/4',pct(+r.same_sign),micro(r.draw_sd)]))
}
function training(){
 const w=windows.filter(r=>!v('seed')||r.seed===v('seed'))
 const val=(a,s,m='loss')=>avg(w.filter(r=>+r.step===s&&r.arm===a).map(r=>r[v('eval')+'_'+m]))
 const t=+v('step'),arms=[['NVFP4','nv'],['BF16 SiTU dW','dw']]
 chart('trend',steps,arms.map(([name,k])=>[name,steps.map(n=>val(k,n)-val('mx',n))]),steps.indexOf(t),fmt)
 table('learning',['Training','Loss','Δ vs NVFP4','Accuracy'],[...arms,['MXFP8','mx']].map(([name,k])=>[name,fmt(val(k,t)),fmt(val(k,t)-val('nv',t)),pct(val(k,t,'accuracy'))]))
}
for(const id of ['at','mode'])el(id).onchange=draw
for(const id of ['seed','eval','step'])el(id).onchange=training
draw()
training()
</script></html>"""
)


def build(root):
    publish(
        root,
        PAGE,
        [
            rows(root, "summary", 81),
            rows(root, "prediction", 78),
            rows(root.parent / "situ_dw", "windows", 312),
        ],
    )


if __name__ == "__main__":
    build(Path("docs/nvfp4_goal/tail/precision/step_loss"))
