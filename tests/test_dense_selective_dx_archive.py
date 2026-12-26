"""Rebuild the dense dX archive and reject broken comparisons."""

import json
import shutil
import subprocess

import pytest

from benchmarks import report_dense_selective_dx as study


@pytest.mark.parametrize(
    "field",
    [
        "control",
        "window",
        "timing",
        "first",
        "rng",
        "sites",
        "orientation",
        "sources",
        "order",
        "state",
        "earlier",
        "init",
    ],
)
def test_reject(field):
    d = json.loads((study.ROOT / "d1024_muon741.json").read_bytes())
    ref, anchor = study.reference("D1024", "muon")
    if field == "control":
        d["history"]["dy"][35][2] += 0.1
    elif field == "window":
        d["window"]["start"] -= 1
    elif field == "timing":
        d["pairs"]["nv_to_dx"]["groups"][1] += 0.01
    elif field == "first":
        d["history"]["dx"][0][2] = d["history"]["dy"][0][2]
    elif field == "rng":
        for f in ("earlier", "final"):
            d[f]["dx"]["rng"] = "0" * 64
    elif field == "sites":
        d["counts"]["dx"]["sites"]["qkv"] -= 1
    elif field == "orientation":
        sites = d["counts"]["dx"]["sites"]
        sites["fresh"] = sites.pop("prepared")
    elif field == "sources":
        del d["sources"]["selective_dx.py"]
    elif field == "order":
        d["rows"][0], d["rows"][1] = d["rows"][1], d["rows"][0]
    elif field == "state":
        d["reused"] = True
    elif field == "earlier":
        d["earlier"]["nv"]["native"][0] += 0.1
    elif field == "init":
        d["meta"]["init"] = "0" * 64
    with pytest.raises(AssertionError):
        study.verify(d, "D1024", "muon", 741, ref, anchor)


def test_archive(tmp_path):
    tables = study.report()
    assert {k: len(v) for k, v in tables.items()} == {
        "seeds": 64,
        "summary": 16,
        "norms": 256,
        "checks": 320,
        "groups": 256,
    }
    for row in tables["summary"]:
        fresh = [
            r
            for r in tables["seeds"]
            if r["seed"] != 741 and all(r[k] == row[k] for k in ("model", "opt", "key"))
        ]
        assert len(fresh) == 3
        assert row["delta"] == pytest.approx(sum(r["delta"] for r in fresh) / 3)
        assert all(r["setup_peak_mib"] is None for r in fresh)
    for name, rows in tables.items():
        path = tmp_path / f"{name}.csv"
        study.prior.write(path, rows)
        assert path.read_bytes() == (study.ROOT / path.name).read_bytes()
    assert study.render(tables) == (study.ROOT / "index.html").read_text()


@pytest.mark.skipif(shutil.which("node") is None, reason="Requires Node.js")
def test_plot():
    code = r"""
const vm=require("vm"),fs=require("fs"),assert=require("assert");
const html=fs.readFileSync(process.argv[1],"utf8");
const nodes=Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],{}]));
for(const [id,value] of Object.entries({opt:"muon",model:"D512",metric:"delta",end:"1500"}))nodes[id].value=value;
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById(k){return nodes[k]}}});
for(const opt of ["adamw","muon"])for(const model of ["D512","D1024"])
 for(const metric of ["delta","common_delta","earlier_delta","late_delta"])for(const end of ["64","384","1250","1500"]){
   for(const [id,v] of Object.entries({opt,model,metric,end}))nodes[id].value=v;
   nodes.end.onchange();
   assert.equal(nodes.plot.innerHTML.match(/<circle/g).length,12);
   for(const k of ["loss","timeline","speed","norm"])assert.equal(nodes[k].innerHTML.match(/<tr>/g).length,5);
   for(const k of ["plot","loss","timeline","speed","norm"])assert(!/NaN|undefined/.test(nodes[k].innerHTML));
 }
"""
    subprocess.run(["node", "-e", code, str(study.ROOT / "index.html")], check=True)
