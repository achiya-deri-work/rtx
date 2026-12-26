"""Check selective gradient packing trials, operand replays and offline plots."""

import json
import shutil
import subprocess

import pytest

from benchmarks import report_e32_selective_dy as study
from benchmarks import report_selective_operands as replay


def read(name):
    return json.loads((study.ROOT / (name + ".json")).read_bytes())


@pytest.mark.parametrize(
    "field",
    ["source", "history", "gradient", "rng", "pair", "mask", "final", "sites", "order"],
)
def test_reject_training(field):
    d = read("muon741")
    if field == "source":
        d["source"]["e32_selective_dy.py"] = "0" * 64
    if field == "history":
        d["history"]["dy"][20] = d["history"]["dy"][19]
    if field == "gradient":
        d["history"]["qko"][0][2] = d["history"]["nv"][0][2]
    if field == "rng":
        d["final"]["qko"]["rng"] = "bad"
    if field == "pair":
        d["pairs"]["nv_to_qko"]["groups"][1] += 0.1
    if field == "mask":
        d["extra"]["inputs"] = "bad"
    if field == "final":
        d["final"]["mx"]["native"][0] += 0.1
    if field == "sites":
        d["counts"]["qko"]["calls"]["qkv"] -= 1
    if field == "order":
        d["rows"][0], d["rows"][1] = d["rows"][1], d["rows"][0]
    with pytest.raises(AssertionError):
        study.verify(d, "muon", 741)


@pytest.mark.parametrize(
    "field", ["duplicate", "partner", "solver", "coupling", "accum", "source", "slice"]
)
def test_reject_replay(field):
    d = read("operands_muon741")
    rows = d["rows"]

    def first(k):
        return next(
            r
            for r in rows
            if r["role"] == "qkv" and r["direction"] == "dw" and r["key"] == k
        )

    nv = first("nv")
    r = first("qko")
    if field == "duplicate":
        rows[-1] = rows[0]
    if field == "partner":
        r["stats"]["partner_only"][2] *= 1.1
    if field == "solver":
        del r["stats"]["ns_k_kernel"]
    if field == "coupling":
        r["outer"] = nv["outer"]
        r["stats"]["v_change"][2] = r["stats"]["v_change"][0] * 0.001
    if field == "accum":
        r["stats"]["accum"][2] = r["stats"]["accum"][0]
    if field == "source":
        d["source"]["trace_e32_selective_dy.py"] = "0" * 64
    if field == "slice":
        r["stats"]["dw_v_kernel"][2] *= 1.2
    with pytest.raises(AssertionError):
        replay.verify(d, read("muon741"))


def test_archive(tmp_path):
    training = study.report()
    operands = replay.report()
    tables = {**training, **operands}
    assert {k: len(v) for k, v in tables.items()} == {
        "seeds": 54,
        "groups": 216,
        "checks": 270,
        "summary": 18,
        "pairs": 14,
        "operands": 848,
        "operand_states": 7632,
        "depth": 144,
    }
    for k, rows in tables.items():
        p = tmp_path / f"{k}.csv"
        study.write(p, rows)
        assert p.read_bytes() == (study.ROOT / p.name).read_bytes()
    assert replay.render(training, operands) == (study.ROOT / "index.html").read_text()


@pytest.mark.skipif(shutil.which("node") is None, reason="Requires Node.js")
def test_dashboard():
    code = r"""
const vm=require("vm"),fs=require("fs"),assert=require("assert");
const html=fs.readFileSync(process.argv[1],"utf8");
const nodes={};
nodes.proj={value:"v"};nodes.depth={};
for(const [k,v] of Object.entries({opt:"muon",metric:"delta",win:"late",variant:"nv",plot:"",loss:"",speed:"",errors:"",coupling:"",solve:"",detail:""}))
 nodes[k]={value:v,innerHTML:""};
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById(k){return nodes[k]}}});
for(const opt of ["adamw","muon"])for(const metric of ["delta","common_delta","late_delta"])
for(const win of ["early","late"])for(const variant of ["nv","dy","qko","qko_three"]){
 for(const [k,v] of Object.entries({opt,metric,win,variant}))nodes[k].value=v;
 nodes.variant.onchange();
 for(const proj of ["q","k","v","o"]){
  nodes.proj.value=proj;
  nodes.proj.onchange();
  assert.equal(nodes.depth.innerHTML.match(/<tr>/g).length,opt==="muon"?13:7);
  assert(!/undefined|NaN/.test(nodes.depth.innerHTML));
 }
 assert.equal(nodes.plot.innerHTML.match(/<circle/g).length,27);
 for(const [k,n] of Object.entries({loss:10,speed:10,errors:5,solve:opt==="muon"?9:5}))
  assert.equal(nodes[k].innerHTML.match(/<tr>/g).length,n);
 for(const k of ["loss","speed","errors","solve","plot","detail","coupling"])
  assert(!/undefined|NaN/.test(nodes[k].innerHTML||nodes[k].textContent));
}
"""
    subprocess.run(["node", "-e", code, str(study.ROOT / "index.html")], check=True)
