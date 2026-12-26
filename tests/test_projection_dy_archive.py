"""Rebuild the cross-model projection study and exercise its matching checks."""

import json
import shutil
import subprocess

import pytest

from benchmarks import report_projection_dy as audit


def test_reproduce(tmp_path):
    tables = audit.report()
    assert {k: len(v) for k, v in tables.items()} == {
        "seeds": 72,
        "groups": 288,
        "summary": 24,
        "checks": 360,
        "clock_e128": 12,
    }
    for name, rows in tables.items():
        f = tmp_path / (name + ".csv")
        audit.write(f, rows)
        assert f.read_bytes() == (audit.ROOT / f.name).read_bytes()
    assert audit.render(tables) == (audit.ROOT / "index.html").read_text()


@pytest.mark.parametrize(
    "field",
    (
        "projection",
        "history",
        "rng",
        "time",
        "validation",
        "order",
        "repair",
        "source",
        "dy",
        "mask",
    ),
)
def test_reject(field):
    model = "D1024" if field in ("dy", "validation") else "E128"
    p, control = audit.inputs(model, "adamw", 741, audit.ROOT)
    d = json.loads(p.read_bytes())
    ref = json.loads(control.read_bytes())
    if field == "projection":
        d["calls"]["qkv"] = 0
    if field == "history":
        d["history"]["mx"][712][0] += 0.001
    if field == "rng":
        d["final"]["nv"]["rng"] = "0" * 64
    if field == "time":
        d["rows"][5]["wall_ms"] = float("nan")
    if field == "validation":
        d["final"]["nv"]["common"][0] += 0.005
    if field == "order":
        d["rows"][0], d["rows"][1] = d["rows"][1], d["rows"][0]
    if field == "repair":
        d["final"]["dy"]["repairs"].append([12, 1])
    if field == "source":
        d["sources"]["situ_angle.py"] = "1" * 64
    if field == "dy":
        d["counts"]["dy"]["dy"] = 0
    if field == "mask":
        d["extra"]["targets"] -= 1
    with pytest.raises(AssertionError):
        audit.verify(d, model, "adamw", 741, ref)


@pytest.mark.skipif(shutil.which("node") is None, reason="Requires Node.js")
def test_offline():
    code = r"""
const fs=require("fs"),vm=require("vm"),assert=require("assert");
const html=fs.readFileSync(process.argv[1],"utf8");
const nodes={};
for(const [k,v] of Object.entries({opt:"muon",field:"delta",model:"E128",plot:"",timing:"",pairs:"",curve:""}))
    nodes[k]={value:v,innerHTML:""};
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById(k){return nodes[k]}}});
for (const opt of ["adamw","muon"])for(const field of ["delta","common_delta","late_delta"])
for(const model of ["E32","E128","D512","D1024"]){
    for(const [k,v] of Object.entries({opt,field,model}))nodes[k].value=v;
    nodes.field.onchange();
    assert.equal(nodes.plot.innerHTML.match(/<circle/g).length,12);
    assert.equal(nodes.curve.innerHTML.match(/<tr>/g).length,6);
    for(const k of ["pairs","timing"])assert.equal(nodes[k].innerHTML.match(/<tr>/g).length,5);
    for(const k of ["pairs","timing","plot","curve"])assert(!/NaN|undefined/.test(nodes[k].innerHTML));
}
"""
    subprocess.run(["node", "-e", code, str(audit.ROOT / "index.html")], check=True)
