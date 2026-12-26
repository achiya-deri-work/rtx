"""Shared presentation helpers for the two head-wise optimizer reports."""

import csv
import json

STYLE = """<style>
:root{font:16px/1.55 system-ui,sans-serif;color:#183047;background:#f3f6f8}
body{margin:auto;max-width:1030px;padding:18px}
section{background:white;border:1px solid #dce2e8;border-radius:12px;padding:16px;margin:18px 0;overflow:auto}
h1,h2{letter-spacing:-.025em;line-height:1.22;margin:.25em 0}
label{display:inline-block;padding:4px 14px 4px 0}select{font:inherit;border-radius:5px;padding:3px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;padding:7px;border-bottom:1px solid #e3e9ef}th:first-child,td:first-child{text-align:left}
svg{width:100%;min-width:630px;font-size:13px}small{color:#455c70}
strong{display:inline-block;margin-right:18px}p{margin:.65em 0}
</style>"""
SCRIPT = """const el=id=>document.getElementById(id),v=id=>el(id).value
const avg=a=>a.reduce((s,x)=>s+Number(x),0)/a.length,fmt=x=>x.toFixed(5),pct=x=>(100*x).toFixed(2)+'%'
const steps=Array.from({length:26},(_,i)=>500+100*i),layers=Array.from({length:16},(_,i)=>i+1)
for(const t of [...steps].reverse())el('step').add(new Option(t,String(t)))
const table=(id,cols,rows)=>el(id).innerHTML='<table><thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
function chart(id,ticks,lines,mark,format){
 const colors=['#006495','#b84714','#00755e','#745296']
 const values=lines.flatMap(l=>l[1]),lo=Math.min(0,...values),hi=Math.max(0,...values)
 const X=i=>91+810*i/(ticks.length-1),Y=y=>244-(y-lo)*218/(hi-lo||1)
 let svg='<svg viewBox="0 0 940 287" role="img" aria-label="'+(id==='trend'?'Validation loss differences by update':'Update error by layer')+'">'
 for(let i=0;i<=4;i++){
  const a=lo+(hi-lo)*i/4
  svg+='<path d="M91 '+Y(a)+'h810" stroke="#dce2e9"/><text x="5" y="'+(Y(a)+5)+'">'+format(a)+'</text>'
 }
 svg+='<path d="M91 '+Y(0)+'h810" stroke="#899bad"/>'
 ticks.forEach((t,i)=>{if(id==='layers'||i%5===0)svg+='<text x="'+X(i)+'" y="270" text-anchor="middle">'+t+'</text>'})
 if(mark>=0)svg+='<path d="M'+X(mark)+' 26v218" stroke="#899bad"/>'
 let legend=''
 lines.forEach(([name,arr],k)=>{
  const color=colors[k]
  legend+='<strong style="color:'+color+'">'+name+' '+format(mark<0?avg(arr):arr[mark])+'</strong>'
  svg+='<polyline points="'+arr.map((a,i)=>X(i)+','+Y(a)).join(' ')+'" stroke="'+color+'" stroke-width="2.4" fill="none"/>'
  arr.forEach((a,i)=>svg+='<circle cx="'+X(i)+'" cy="'+Y(a)+'" fill="'+color+'" r="3"><title>'+name+' · '+ticks[i]+' · '+format(a)+'</title></circle>')
 })
 el(id).innerHTML=legend+svg+'</svg>'
}
"""


def rows(dest, name, n):
    with (dest / (name + ".csv")).open() as f:
        a = list(csv.DictReader(f))
    if len(a) != n:
        raise ValueError("Incomplete " + name)
    return a


def publish(dest, page, data):
    (dest / "index.html").write_text(
        page.replace(
            "DATA", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        )
    )
