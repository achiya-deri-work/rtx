"""Offline curves and held-out scores for E128 expert-only RMS normalization."""

import argparse
import csv
from pathlib import Path

from .plot_situ_bound_directions import write_chart
from .train_situ_wide_rms import ROOT

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · E128 update normalization</title>
<style>STYLE_HERE</style>
<header>RTX &nbsp; / &nbsp; E128 &nbsp; / &nbsp; 165.6M DECODER</header>
<h1>Per-matrix RMS on routed experts</h1>
<p>Each run uses 98.3 million next-byte targets. All projections use the indicated training precision. The only optimizer change is the scale of routed gate, up and down updates. Dense Muon projections keep their shape multiplier.</p>
<nav>
<label>Seed<select id="seed"><option value="">Three-seed mean</option><option>721</option><option>722</option><option>723</option></select></label>
<label>Metric<select id="metric"><option value="loss">Loss in nats per byte</option><option value="accuracy">Accuracy (%)</option></select></label>
<label>Endpoint validation split<select id="split"><option value="primary">Primary</option><option value="adjacent">Adjacent</option></select></label>
</nav>
<article>
<h2 id="heading"></h2>
<p id="unit"></p>
<div class="wrap"><table id="scores"></table></div>
<p><small>Each MXFP8 evaluation option uses the same NVFP4-trained weights. The MXFP8 training control always uses MXFP8 for evaluation. The late window averages steps 2,600 to 3,000 every 100 updates.</small></p>
</article>
<article><h2>How much does normalization help?</h2>
<p>Primary validation split, native precision. Per-matrix minus shape. <b style="color:#0b7667">● NVFP4</b> &nbsp; <b style="color:#a8470b">● MXFP8</b></p>
<div class="wrap" id="change"></div>
<h2>Precision gap over training</h2>
<p>Primary validation split. NVFP4 minus MXFP8. <b style="color:#455e72">● Shape</b> &nbsp; <b style="color:#78419b">● Per matrix</b></p>
<div class="wrap" id="gap"></div>
<p><small>Both charts sample every 300 updates. Hover for values. The adjacent split has only late evaluations.</small></p>
</article>
<article><h2>Full model timings at 32,768 targets per step</h2>
<div class="wrap"><table id="speed"></table></div>
<p><small>Separate four-way GPU 0 benchmark on seed 721. Medians in milliseconds. The speed ratio compares paired groups. Optimizer time samples the last step of each 50-step window.</small></p></article>
<p><a href="README.md">Study</a> · <a href="protocol.md">Protocol</a> · <a href="summary.csv">Precision bounds</a> · <a href="changes.csv">Paired changes</a> · <a href="trajectory.csv">All checkpoints</a> · <a href="paired.csv">Clocks</a></p>
<script>
const data=DATA_HERE,get=k=>document.getElementById(k),steps=Array.from({length:10},(_,i)=>300*(i+1));
PLOT_HERE
const avg=vs=>vs.reduce((a,b)=>a+b,0)/vs.length;
const sub=(x,y)=>x.map((a,i)=>a-y[i]);
function render(){
 const [seed,metric,split]=['seed','metric','split'].map(k=>get(k).value);
 const selected=r=>!seed||r.seed===seed;
 const loss=metric==='loss', scale=loss?1:100, digits=loss?5:3,fmt=n=>n.toFixed(digits);
 const dataRows=data.scores.filter(r=>selected(r)&&r.split===split);
 get('heading').textContent=(loss?'Held-out loss':'Held-out accuracy (%)')+' · '+split+' split';
 get('unit').textContent=loss?'Lower is better. Negative change means lower loss.':'Higher is better. Changes are in percentage points.';
 const names=['MXFP8 training','NVFP4 training','NVFP4 · final block MXFP8','NVFP4 · all blocks MXFP8'];
 const rows=['baseline','native','last','common'].map((v,i)=>{
   const score=(rule,last)=>scale*avg(dataRows.filter(r=>r.rule===rule&&(!last||r.step==='3000')).map(r=>+r[v+'_'+metric]));
   const a=score('shape',true),b=score('rms',true);
   return [names[i],fmt(a),fmt(b),fmt(b-a),fmt(score('rms',false)-score('shape',false))];
 });
 table('scores',[['Training and evaluation','Shape · 3,000','RMS · 3,000','Change','Late change'],...rows]);
 const curves=(rule,arm)=>steps.map(s=>scale*avg(data.trajectory.filter(r=>selected(r)&&r.rule===rule&&+r.step===s).map(r=>+r[arm+'_val_'+metric])));
 const a=curves('shape','packed'),b=curves('rms','packed'),c=curves('shape','baseline'),d=curves('rms','baseline');
 plot('change',[[sub(b,a),'#0b7667'],[sub(d,c),'#a8470b']],digits,true);
 plot('gap',[[sub(a,c),'#455e72'],[sub(b,d),'#78419b']],digits,true);
 const labels=['NVFP4 · shape → RMS','MXFP8 · shape → RMS','Shape · MXFP8 → NVFP4','RMS · MXFP8 → NVFP4'];
 const speed=data.paired.filter(r=>r.metric==='wall_ms').map((r,i)=>{
   const opt=data.paired.find(p=>p.control===r.control&&p.trial===r.trial&&p.metric==='optimizer');
   return [labels[i],(+r.a_p50).toFixed(3),(+r.b_p50).toFixed(3),(+r.paired_speedup).toFixed(3)+'×',(+opt.a_p50).toFixed(3)+' → '+(+opt.b_p50).toFixed(3)];
 });
 table('speed',[['Comparison','Control','Trial','Speed','Optimizer'],...speed]);
}
for(const k of ['seed','metric','split']) get(k).onchange=render;
render();
</script></html>
"""


def render(root):
    data = {}
    for name, n in (("scores", 60), ("trajectory", 180), ("paired", 20)):
        with (root / f"{name}.csv").open() as f:
            data[name] = list(csv.DictReader(f))
        assert len(data[name]) == n
    write_chart(root, PAGE, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=ROOT)
    render(p.parse_args().root)
