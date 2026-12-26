"""Offline interactive comparison of paired E32 validation curves."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path("docs/nvfp4_goal/directional/writeback/selection/decoder")
HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RTX · E32 learning</title>
<style>
*{box-sizing:border-box}body{max-width:1000px;margin:auto;padding:2em 4vw;background:#f4f6f5;color:#18343e;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2{letter-spacing:-.025em;margin:.3em 0;line-height:1.2}h2{font-size:1.16rem}
article{background:white;border:1px solid #d7e3e0;border-radius:12px;padding:1.1em;margin:1em 0}
a,header,.nv{color:#006c60}header{font-weight:700;letter-spacing:.1em;font-size:.8em}
nav{display:flex;flex-wrap:wrap;gap:1.3em}select{display:block;background:white;color:inherit;font:inherit;padding:.3em;border-radius:.3em;border:1px solid #9eafb2}
small{color:#3b5560}svg{width:100%;display:block;min-width:570px;fill:#365467;font-size:14px}
.wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:.91em;white-space:nowrap}
td,th{text-align:right;padding:.48em;border-bottom:1px solid #e0e6e7}td:first-child,th:first-child{text-align:left}
.mx{color:#934810} .dot{cursor:help} .dot:hover{r:6}
</style>
<header>RTX &nbsp; / &nbsp; TRAINING STUDIES</header>
<h1>Routed SiTU in a 49M decoder</h1>
<p>Both NVFP4 schedules gave identical trajectories. Compare the selected schedule with MXFP8 on the same data. Only routed expert precision changes. Each point scores 16 held-out batches.</p>
<nav>
<label>Tokens per step<select id="pool"><option>8192</option><option>4096</option></select></label>
<label>Initialization and order<select id="seed"><option value="">Three-seed mean</option><option>731</option><option>732</option><option>733</option></select></label>
<label>Evaluation<select id="view"><option value="native">Native</option><option value="common">Common BF16</option></select></label>
<label>Metric<select id="metric"><option value="loss">Loss</option><option value="acc_pct">Accuracy</option></select></label>
</nav>
<article><h2 id="heading"></h2>
<p><b class="nv">● NVFP4</b> &nbsp; <b class="mx">● MXFP8</b></p>
<div class="wrap" id="overall"></div>
<h2>NVFP4 minus MXFP8</h2><small id="hint"></small>
<div class="wrap" id="gap"></div>
<div class="wrap"><table id="results"></table></div></article>
<article><h2>Selected schedule per block</h2><p>Each layer compares six resident CUDA graphs. The ratios below come from selection timings on supplied routes. The decoder trains with live routes.</p>
<div class="wrap"><table id="picks"></table></div></article>
<p><a href="README.md">Study notes</a> · <a href="protocol.md">Protocol</a> · <a href="scores.csv">Scores</a> · <a href="selections.csv">Selections</a></p>
<script>
const data=DATA_HERE, get=id=>document.getElementById(id), steps=Array.from({length:10},(_,i)=>(i+1)*100);
function plot(id,series,precision,zero){
 const vals=series.flatMap(s=>s[0]); if(zero) vals.push(0);
 const max=Math.max(...vals),min=Math.min(...vals),dy=(max-min||.01)*.08,lo=min-dy,hi=max+dy;
 const x=i=>92+79*i,y=v=>195-(v-lo)*173/(hi-lo);
 let svg='<svg viewBox="0 0 855 248" role="img" aria-label="'+get("heading").textContent+(zero?" difference":"")+'">';
 for(let j=0;j<=4;j++){
  const v=lo+(hi-lo)*j/4;
  svg+='<path d="M85 '+y(v)+' H818" stroke="#e3eaef"/><text x="76" y="'+(y(v)+5)+'" text-anchor="end">'+v.toFixed(precision)+'</text>';
 }
 if(zero)svg+='<path d="M85 '+y(0)+' H818" stroke="#5d7381" stroke-dasharray="5 3"/>';
 steps.forEach((s,i)=>svg+='<text x="'+x(i)+'" y="219" text-anchor="middle">'+s+'</text>');
 for(const [vs,color] of series){
  svg+='<polyline stroke="'+color+'" stroke-width="2.4" fill="none" points="'+vs.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';
  vs.forEach((v,i)=>svg+='<circle class="dot" cx="'+x(i)+'" cy="'+y(v)+'" r="3.5" fill="'+color+'"><title>Step '+steps[i]+' · '+v.toFixed(precision+2)+'</title></circle>');
 }
 get(id).innerHTML=svg+'<text x="452" y="242" text-anchor="middle">AdamW updates</text></svg>';
}
function table(id,rows){
 get(id).innerHTML=rows.map((row,i)=>'<tr>'+row.map(v=>i?'<td>'+v+'</td>':'<th>'+v+'</th>').join('')+'</tr>').join('');
}
function render(){
 const tokens=get('pool').value,seed=get('seed').value,view=get('view').value,k=get('metric').value;
 const loss=k==='loss',digits=loss?5:3;
 const rows=data.scores.filter(r=>r.tokens===tokens&&(!seed||r.seed===seed)&&r.view===view);
 const avg=(arr,field)=>arr.reduce((a,r)=>a+Number(r[field]),0)/arr.length;
 const curve=f=>steps.map(s=>avg(rows.filter(r=>+r.step===s),f+'_'+k));
 const a=curve('nv'),b=curve('mx'),d=a.map((v,i)=>v-b[i]);
 get('heading').textContent=loss?'Validation loss in nats per byte':'Validation accuracy in percent';
 get('hint').textContent=loss?'Negative values favor NVFP4.':'Positive values favor NVFP4. Differences are in percentage points.';
 plot('overall',[[a,'#007765'],[b,'#af581d']],loss?3:2,false);
 plot('gap',[[d,'#3468a3']],digits,true);
 const r=[['Window','NVFP4','MXFP8','Difference']];
 for(const [name,n] of [['Step 1,000',1],['Last three checks',3]]) r.push([name,...[a,b,d].map(v=>(v.slice(-n).reduce((s,x)=>s+x,0)/n).toFixed(digits))]);
 table('results',r);
 table('picks',[['Block','Schedule','Relative to cache','Faster groups'],...data.picks.filter(r=>r.tokens===tokens).map(r=>[+r.block+1,r.selected.replaceAll('_',' '),(+r.vs_cached).toFixed(4)+'×',r.selected===r.cached?'Retained':r.wins+' / 4'])]);
}
document.querySelectorAll('select').forEach(e=>e.addEventListener('change',render)); render();
</script></html>"""


def render(root, *, expert_muon=False):
    data = {}
    for name, file in (("scores", "scores"), ("picks", "selections")):
        with (root / f"{file}.csv").open() as f:
            data[name] = list(csv.DictReader(f))
    assert len(data["scores"]) == 120 and len(data["picks"]) == 12
    page = HTML
    if expert_muon:
        page = (
            page.replace("RTX · E32 learning", "RTX · E32 expert Muon")
            .replace("Routed SiTU in a 49M decoder", "Expert Muon in a 49M decoder")
            .replace("AdamW updates", "Training updates")
            .replace(
                '<div class="wrap" id="gap"></div>',
                '<p><b style="color:#3468a3">● Expert Muon</b> &nbsp; '
                '<b style="color:#965576">● AdamW</b></p>'
                '<div class="wrap" id="gap"></div>'
                "<p>Both lines show the precision gap. The table below reports expert Muon. "
                '<a href="../index.html">View the AdamW runs</a></p>',
            )
            .replace(
                "plot('gap',[[d,'#3468a3']],digits,true);",
                """const control=steps.map(s=>avg(rows.filter(r=>+r.step===s),loss?'adam_delta_loss':'adam_delta_pp'));
 plot('gap',[[control,'#965576'],[d,'#3468a3']],digits,true);""",
            )
            .replace(
                "Relative to cache','Faster groups",
                "Relative to cache','Behind best on confirmation",
            )
            .replace(
                "r.selected===r.cached?'Retained':r.wins+' / 4'",
                "(+r.regret_pct).toFixed(3)+'%'",
            )
            .replace(
                "Both NVFP4 schedules",
                "Routed experts use Muon. Other weights use AdamW. Both NVFP4 schedules",
            )
        )
    return page.replace(
        "DATA_HERE", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    p.add_argument("--expert-muon", action="store_true")
    args = p.parse_args()
    (args.root / "index.html").write_text(
        render(args.root, expert_muon=args.expert_muon)
    )
