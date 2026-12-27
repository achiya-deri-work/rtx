"""Check matched training records and build offline TinyStories learning curves."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = ("fixed", "story")


def winners(obj):
    if isinstance(obj, dict):
        if "winner" in obj:
            return [obj["winner"], obj.get("selected")]
        return {k: winners(v) for k, v in obj.items() if isinstance(v, dict)}
    return None


def read(folder):
    info = json.loads((folder / "manifest.json").read_text())
    n = info["batch_tokens"]
    metrics = [
        json.loads(s)
        for s in (folder / "metrics.jsonl").read_text().splitlines()
        if s.endswith("}")
    ]
    records = (folder / "steps.csv").read_text().splitlines(keepends=True)
    a = np.genfromtxt(
        [s for s in records if s.endswith("\n")], names=True, delimiter=",", ndmin=1
    )
    assert np.array_equal(a["step"], np.arange(1, len(a) + 1))
    assert np.array_equal(a["tokens"], a["step"] * n)
    assert all(np.isfinite(a[k]).all() for k in a.dtype.names)
    assert (a["seconds"] > 0).all() and (a["clip"] <= 1).all()
    val = {(e["step"], e["layout"]): e for e in metrics if e["event"] == "validation"}
    start = val[0, "story"]["time"]
    points = []
    prev = 0
    for step, layout in sorted(val):
        if layout != "story" or step == 0:
            continue
        assert prev < step <= len(a)
        block = a[prev:step]
        times = a[max(prev, 5) : step]["seconds"]
        row = {
            "step": step,
            "tokens": step * n,
            "seconds": val[step, "story"]["time"] - start,
            "train_loss": float(block["loss"].mean()),
            "train_accuracy": float(block["accuracy"].mean()),
            "norm": float(np.median(block["norm"])),
            "clipped": float((block["clip"] < 1).mean()),
            "pair_ratio": float(block["pairs"].mean() / n / 512),
            "speed": float(n / times.mean()) if len(times) else None,
        }
        for test in ARMS:
            sample = val[step, test]
            assert sample["tokens"] == step * n
            for key in ("val_loss", "val_accuracy", "byte_loss", "byte_accuracy"):
                row[test + "_" + key] = sample[key]
        points.append(row)
        prev = step
    if not points:
        raise ValueError("Waiting for validation")
    done = (folder / "done.json").exists()
    if done:
        assert prev == len(a) == info["steps"]
        assert a["pairs"].sum() == info["train"]["pairs"]
    times = a["seconds"][5:]
    stats = {
        "complete": done,
        "samples": len(times),
        "tokens_per_second": float(n / times.mean()),
        "timing_ms": np.percentile(times * 1000, [50, 95, 99]).tolist(),
        "wall_tokens_per_second": points[-1]["tokens"] / points[-1]["seconds"],
        "repairs": int(a["repairs"].max()),
        "max_norm": float(a["norm"].max()),
        "median_last_100_norm": float(np.median(a["norm"][-100:])),
        "clipped_last_100": float((a["clip"][-100:] < 1).mean()),
        "initial": {
            k: {f: v for f, v in val[0, k].items() if f != "time"} for k in ARMS
        },
    }
    return info, stats, points, winners(json.loads((folder / "plans.json").read_text()))


def build(fixed, story, out):
    out.mkdir(parents=True, exist_ok=True)
    left, right = read(fixed), read(story)
    assert left[0]["layout"] == "fixed" and right[0]["layout"] == "story"
    for key in left[0]:
        if key not in ("layout", "device", "train"):
            assert left[0][key] == right[0][key], key
    assert left[1]["initial"] == right[1]["initial"]
    runs = {"fixed": left[2], "story": right[2]}
    results = {
        name: {"manifest": info, "stats": stats, "latest": points[-1]}
        for name, (info, stats, points, _) in zip(ARMS, (left, right), strict=True)
    }
    results["same_schedule"] = left[3] == right[3]
    (out / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    with (out / "curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["training", *left[2][0]], lineterminator="\n"
        )
        writer.writeheader()
        for layout, points in runs.items():
            for row in points:
                writer.writerow({"training": layout, **row})
    curves = {
        arm: [
            {k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()}
            for r in data
        ]
        for arm, data in runs.items()
    }
    (out / "index.html").write_text(
        PAGE.replace("__RUNS__", json.dumps(curves, allow_nan=False))
    )


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RTX • Packed TinyStories</title>
<style>
body{margin:auto;max-width:1180px;padding:24px;background:#f4f6f9;color:#142d42;font:15px system-ui}
h1{letter-spacing:-1px;margin:6px 0}h2{margin:3px 0 8px;font-size:16px}
p{color:#455a70;line-height:1.6}header{display:flex;flex-wrap:wrap;gap:18px;align-items:center;margin:20px 0}
select{font:inherit;color:inherit;background:white;border:1px solid #bcc8da;border-radius:6px;padding:7px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(435px,100%),1fr));gap:16px}
article{background:white;padding:16px;border-radius:12px;border:1px solid #dce3e9}
svg{display:block;width:100%;overflow:visible;font:12px system-ui;fill:#4d6173}
output{display:block;font-size:14px;font-variant-numeric:tabular-nums}
</style>
<b>RTX &nbsp; / &nbsp; 1B BIDIRECTIONAL MoE</b>
<h1>Fixed windows and packed stories</h1>
<p>51,200 tokens per update · 100 experts · top 4 · NVFP4 projections and experts · MXFP8 attention · Muon</p>
<header>
<label>Validate on <select id="layout"><option value="story">Story boundaries</option><option value="fixed">512-token windows</option></select></label>
<label>Compare by <select id="axis"><option value="tokens">Tokens (M)</option><option value="seconds">Elapsed minutes</option></select></label>
<label><input type="checkbox" checked id="bytes"> Exclude separators</label>
<label><input type="checkbox" id="tail"> Last half</label>
</header><section></section>
<p>Hover or tap to compare nearest observations. Curves start at the first trained evaluation. Each point covers the updates since the previous evaluation. Step rates exclude the first five updates, validation and graph capture. Elapsed time includes validation and the first optimizer step. Runs used separate RTX 5090s.</p>
<script>
const runs=__RUNS__, arms=['fixed','story'], colors=['#1551a2','#af4905'], names=['Fixed','Packed'];
const el=id=>document.getElementById(id);
function plot(){
 const area=document.querySelector('section');area.replaceChildren();
 const axis=el('axis').value, tok=axis==='tokens', prefix=el('layout').value+(el('bytes').checked?'_byte_':'_val_');
 const data=arms.map(a=>runs[a].slice(el('tail').checked?Math.floor(runs[a].length/2):0));
 const xx=r=>r[axis]/(tok?1e6:60), lo=Math.min(...data.flat().map(xx)), hi=Math.max(...data.flat().map(xx));
 const X=r=>54+(xx(r)-lo)*435/Math.max(hi-lo,1e-8);
 for(const [title,key,mul,digits] of [['Validation loss',prefix+'loss',1,4],['Masked accuracy (%)',prefix+'accuracy',100,3],['Training rate (k tokens/s)','speed',.001,1],['Median gradient norm before clipping','norm',1,3]]){
 const yy=r=>r[key]*mul, all=data.flat().map(yy), min=Math.min(...all), max=Math.max(...all), dy=Math.max(max-min,1e-8);
 const Y=r=>185-160*(yy(r)-min)/dy;
 let s='';
 for(let i=0;i<5;i++){
 let y=185-i*40;
 s+='<path stroke="#e1e8ef" d="M54 '+y+'H489"/><text x="46" y="'+(y+4)+'" text-anchor="end">'+(min+dy*i/4).toFixed(Math.min(3,digits))+'</text><text x="'+(54+i*435/4)+'" y="211" text-anchor="middle">'+(lo+(hi-lo)*i/4).toFixed(1)+'</text>';
 }
 data.forEach((rows,i)=>s+='<polyline stroke="'+colors[i]+'" stroke-width="2.4" fill="none" points="'+rows.map(r=>X(r)+','+Y(r)).join(' ')+'"/><circle r="4" fill="'+colors[i]+'"/>');
 const card=document.createElement('article');area.append(card);
 card.innerHTML='<h2>'+title+'</h2><svg viewBox="0 0 510 225">'+s+'</svg><output></output>';
 const svg=card.querySelector('svg');
 function display(x){
 card.querySelector('output').innerHTML=data.map((rows,i)=>{
 const r=rows.reduce((a,b)=>Math.abs(X(a)-x)<Math.abs(X(b)-x)?a:b);
 const dot=svg.querySelectorAll('circle')[i];dot.setAttribute('cx',X(r));dot.setAttribute('cy',Y(r));
 return '<b style="color:'+colors[i]+'">'+names[i]+' '+yy(r).toFixed(digits)+'</b> · step '+r.step;
 }).join(' &nbsp; ');
 }
 svg.onpointermove=e=>display((e.clientX-svg.getBoundingClientRect().left)*510/svg.getBoundingClientRect().width);
 svg.onpointerleave=()=>display(510);display(510);
 }
}
document.querySelectorAll('select,input').forEach(x=>x.onchange=plot);plot();
</script></html>"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("story", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.fixed, args.story, args.out)
