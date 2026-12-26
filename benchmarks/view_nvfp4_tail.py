"""Self-contained comparison of matched tail-precision learning curves."""

import argparse
import csv
import json
from pathlib import Path

HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>Late projections · RTX NVFP4</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font:15px system-ui;background:#f7f8fa;color:#182439;max-width:1150px;margin:2rem auto;padding:0 1rem}
h1,h2{letter-spacing:-.04em;margin:.6rem 0}
select,button{border:1px solid #c6ccd3;border-radius:6px;background:white;padding:.4rem;color:inherit}
main{background:white;padding:1.2rem;border-radius:12px;border:1px solid #dee4ea;margin:1rem 0;overflow:auto}
table{font-variant-numeric:tabular-nums;border-spacing:0;width:100%;font-size:.92rem;white-space:nowrap}
td,th{text-align:right;padding:.45rem;border-bottom:1px solid #e7eaee}
tr:hover,.picked{background:#e2effb;cursor:pointer}
td:first-child,th:first-child{text-align:left}
.good{color:#007661}.bad{color:#ab4623}
svg{width:100%;min-width:620px}text{font:13px system-ui;fill:#566274}
fieldset{border:0;padding:.3rem 0;display:flex;flex-wrap:wrap;gap:.55rem;align-items:center}
#status{font-weight:600;margin:1rem 0}
</style>
<h1>Late projections and residuals</h1>
<p>NVFP4 training · Muon · SiTU · RMS prenorm and QK norm · 4,096 targets per update</p>
<main>
<fieldset>Compare <select id="choice"></select> with <select id="reference"></select>
<select id="metric">
<option value="loss">Validation loss</option><option value="accuracy">Accuracy (%)</option>
<option value="common">Common BF16 loss</option><option value="train_loss">Training loss</option>
<option value="grad_norm">Gradient norm</option><option value="residual_rms">Residual RMS</option>
<option value="ffn_rms">SiTU branch RMS</option><option value="att_rms">Attention branch RMS</option>
<option value="residual_amax">Residual maximum magnitude</option>
<option value="att_gain_rms">Attention gain RMS</option>
<option value="ffn_gain_rms">SiTU gain RMS</option>
</select>
<label>Block <select id="layer"></select></label>
<label><input type="checkbox" id="delta" checked>Paired difference</label></fieldset>
<div id="status"></div>
<div id="plot"></div>
<small>Lines show individual seeds. In difference view each point subtracts the reference for the same seed. RMS and maximum magnitudes use the selected block on the first validation batch. Hover over points for values.</small></main>
<h2>Mean held-out results</h2>
<p>Choose a row to inspect its trajectory. Late loss averages the final three evaluations. Changes below use the prenorm NVFP4 reference. Wins count seeds with lower late loss.</p>
<main><table><thead><tr><th>Run</th><th>Late loss</th><th>Δ late</th><th>Wins</th><th>Final loss</th><th>Accuracy</th><th>BF16 loss</th><th>Final RMS</th><th>Clip rate</th></tr></thead><tbody></tbody></table></main>
<p>V, O and D designate value, attention output and FFN down. The suffix on projection combinations gives the number of upgraded blocks. Suffix 32 on a residual policy indicates FP32 accumulation. See <a href="../README.md">study notes</a> for the controls.</p>
<script>
const [means,data]=DATA;
const el=id=>document.getElementById(id), seeds=[...new Set(data.map(r=>r.seed))];
const fixed=(x,k=5)=>Number(x).toFixed(k);
const depth=data[0].residual_rms.length;
for(let i=1;i<=depth;i++)el('layer').add(new Option(i,i));
el('layer').value=depth;
for(const r of means){
  for(const id of ['choice','reference'])el(id).add(new Option(r.arm,r.arm));
  const row=document.querySelector('tbody').insertRow();
  row.dataset.arm=r.arm;
  row.innerHTML='<td>'+[r.arm,fixed(r.late),fixed(r.delta_late),r.wins+'/'+r.n,fixed(r.loss),fixed(100*r.accuracy,3)+'%',fixed(r.common),fixed(r.final_rms,4),fixed(100*r.clip,1)+'%'].join('</td><td>')+'</td>';
  row.cells[2].className=r.delta_late<0?'good':r.delta_late>0?'bad':'';
  row.onclick=()=>{el('choice').value=r.arm;draw()};
}
el('choice').value=means.find(r=>r.arm!=='pre').arm;
el('reference').value='pre';
function draw(){
  const m=el('metric').value, selected=el('choice').value, base=el('reference').value, diff=el('delta').checked;
  const factor=m==='accuracy'?100:1;
  const lines=[];
  const val=r=>Array.isArray(r[m]) ? r[m][Number(el('layer').value)-1] : r[m];
  el('layer').disabled=!Array.isArray(data[0][m]);
  for(const seed of seeds){
    const series=arm=>data.filter(r=>r.seed===seed&&r.arm===arm&&val(r)!=null).map(r=>[r.step,val(r)*factor]);
    const a=series(selected), b=series(base);
    if(!a.length || !b.length){
      if(a.length)lines.push([selected+' '+seed,a]);
      if(b.length)lines.push([base+' '+seed,b]);
      continue;
    }
    if(diff) lines.push([seed,a.map(([x,y],i)=>[x,y-b[i][1]])]);
    else lines.push([selected+' '+seed,a],[base+' '+seed,b]);
  }
  if(!lines.length){
    el('status').innerHTML='Neither run has a learned post-branch gain.';
    el('plot').innerHTML='';
    return;
  }
  const xs=lines.flatMap(t=>t[1].map(q=>q[0])),ys=lines.flatMap(t=>t[1].map(q=>q[1]));
  let lo=Math.min(...ys),hi=Math.max(...ys);
  if(diff){lo=Math.min(0,lo);hi=Math.max(0,hi)}
  if(hi===lo){hi+=0.01;lo-=0.01}
  const px=x=>90+790*x/Math.max(...xs),py=y=>245-(y-lo)*220/(hi-lo);
  let html='<svg viewBox="0 0 910 285">';
  for(let i=0;i<5;i++){let y=lo+(hi-lo)*i/4;html+='<path stroke="#dfe5ea" d="M90 '+py(y)+'h790"/><text x="4" y="'+(py(y)+4)+'">'+fixed(y,5)+'</text>'}
  if(diff)html+='<path stroke="#69788a" stroke-dasharray="4 4" d="M90 '+py(0)+'h790"/>';
  for(const x of new Set(xs))html+='<text text-anchor="middle" x="'+px(x)+'" y="270">'+x+'</text>';
  el('status').innerHTML=m.includes('gain') && diff && typeof lines[0][0]==='string' ? 'One gain available, showing raw values. ' : '';
  lines.forEach(([label,pts],i)=>{
    let c=['#086ba9','#d35a12','#008477','#794bb2','#a42648','#627a0d'][i%6];
    el('status').innerHTML+='<span style="color:'+c+'">'+label+' · '+fixed(pts.at(-1)[1])+'</span> &nbsp; ';
    html+='<polyline fill="none" stroke="'+c+'" stroke-width="2.2" points="'+pts.map(([x,y])=>px(x)+','+py(y)).join(' ')+'"/>';
    for(const [x,y] of pts)html+='<circle cx="'+px(x)+'" cy="'+py(y)+'" r="4" fill="'+c+'"><title>'+label+' · '+x+' updates · '+fixed(y,6)+'</title></circle>';
  });
  el('plot').innerHTML=html+'</svg>';
  for(const tr of document.querySelectorAll('tbody tr'))tr.classList.toggle('picked',tr.dataset.arm===selected);
}
document.querySelectorAll('select,input').forEach(node=>node.onchange=draw);draw();
</script></html>"""


def build(root):
    def rows(file):
        with (root / file).open() as f:
            return [
                {
                    k: (v if k == "arm" else float(v) if v else None)
                    for k, v in row.items()
                }
                for row in csv.DictReader(f)
            ]

    means = sorted(rows("summary.csv"), key=lambda r: r["late"])
    layers = rows("layers.csv")
    depth = max(r["layer"] for r in layers)
    key = ("arm", "seed", "step")

    def ident(r):
        return tuple(r[k] for k in key)

    fields = (
        "att_rms",
        "ffn_rms",
        "residual_rms",
        "residual_amax",
        "att_gain_rms",
        "ffn_gain_rms",
    )
    entries = {}
    for row in layers:
        e = entries.setdefault(ident(row), {k: [] for k in fields})
        for k in fields:
            e[k].append(row[k])
            if len(e[k]) != row["layer"]:
                raise ValueError("Misordered layer")
    data = [r | entries[ident(r)] for r in rows("trajectories.csv")]
    if any(len(r[fields[0]]) != depth for r in data):
        raise ValueError("Missing layer")
    (root / "index.html").write_text(
        HTML.replace(
            "=DATA;",
            "="
            + json.dumps([means, data], allow_nan=False, separators=(",", ":"))
            + ";",
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
