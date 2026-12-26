"""Regression checks for the measured E32 V and O dW experiment."""

import json
import shutil
import subprocess

import pytest

from benchmarks import report_e32_activation_dw as report


def read(stem):
    return json.loads((report.ROOT / f"{stem}.json").read_bytes())


@pytest.mark.parametrize(
    "field",
    [
        "mask",
        "seed",
        "weight",
        "checkpoint",
        "common",
        "first",
        "frozen",
        "rng",
        "mode",
        "visit",
        "source",
        "finite",
        "preflight",
    ],
)
def test_reject_run(field):
    base, digest = report.control("muon", 741)
    key = "qko_dx" if field in ("checkpoint", "common", "frozen") else "v"
    d = read("muon741_" + key)
    if field == "mask":
        d["window"]["inputs"] = "0" * 64
    if field == "seed":
        d["meta"]["seed"] += 1
    if field == "weight":
        d["meta"]["init"] = "0" * 64
    if field == "checkpoint":
        d["checks"][0]["native"][0] += 1
    if field == "common":
        d["prior"]["common"][0] += 0.01
    if field == "first":
        d["history"][0][0] += 0.001
    if field == "frozen":
        d["history"][-1] = d["history"][-2]
    if field == "rng":
        d["rng"] = "0" * 64
    if field == "mode":
        d["flags"] = report.flags("o")
    if field == "visit":
        d["visits"][8][0][0] = 5
    if field == "source":
        d["source"]["train_e32_activation_dw.py"] = "1" * 64
    if field == "finite":
        d["fresh"]["common"][0] = float("nan")
    if field == "preflight":
        d["preflight"][1] = 0.23
    with pytest.raises(AssertionError):
        report.verify(d, key, base, digest)


@pytest.mark.parametrize(
    "field",
    [
        "order",
        "control",
        "raw",
        "other",
        "stage",
        "source",
        "operand",
        "first",
        "lifetime",
    ],
)
def test_reject_replay(field):
    ref, _ = report.control("adamw", 742)
    d = read("replay_adamw742")
    first = {k: read("adamw742_" + k)["history"][0][2] for k in report.ROLES}
    r = d["rows"][-1]
    if field == "order":
        r["step"] = 1
    if field == "control":
        r["norms"]["nv"] += 1
    if field == "raw":
        r["stats"]["both"]["raw"][0][2] += 1
    if field == "other":
        r["unchanged"] -= 1
    if field == "stage":
        del r["stats"]["o"]["moment"]
    if field == "source":
        d["source"]["replay_e32_activation_dw.py"] = "0" * 64
    if field == "operand":
        r["stats"]["v"]["raw"][1][2] *= 2
    if field == "first":
        first["dy"] += 1
    if field == "lifetime":
        r["decode_error"][3] = 0.5
    with pytest.raises(AssertionError):
        report.verify_replay(d, ref, first)


def test_factor_effects():
    rows = []
    offsets = {"decoded": 0, "v": 1, "o": 2, "vo": 7, "dy": 11, "both": 26}
    for opt in report.OPTS:
        for seed in report.SEEDS:
            for key, offset in offsets.items():
                rows.append(
                    {
                        "opt": opt,
                        "seed": seed,
                        "key": key,
                        **dict.fromkeys(report.FIELDS, offset + seed),
                    }
                )
    for r in report.interactions(rows):
        assert r["a_mean"] + r["b_mean"] == r["joint"]
        assert (
            r["interaction"]
            == r["b_second"] - r["b_first"]
            == r["a_second"] - r["a_first"]
        )
        assert r["a_mean"] == (3 if r["a"] == "v" else 11)


def test_archive(tmp_path):
    t = report.report()
    assert {k: len(v) for k, v in t.items()} == {
        "seeds": 54,
        "summary": 18,
        "checks": 270,
        "pairs": 36,
        "interactions": 84,
        "states": 6174,
        "training": 378,
        "stages": 588,
    }
    for k, v in t.items():
        path = tmp_path / f"{k}.csv"
        report.write(path, v)
        assert path.read_bytes() == (report.ROOT / path.name).read_bytes()
    assert report.render(t) == (report.ROOT / "index.html").read_text()


@pytest.mark.skipif(shutil.which("node") is None, reason="Requires Node.js")
def test_dashboard():
    code = r"""
const vm=require("vm"),fs=require("fs"),assert=require("assert");
const html=fs.readFileSync(process.argv[1],"utf8");
const nodes={training:{value:"delta"},stability:{}};
for(const [k,v] of Object.entries({opt:"muon",ref:"decoded",score:"loss",proj:"o",block:"0",period:"late",plot:"",scores:"",errors:"",timeline:""}))nodes[k]={value:v,innerHTML:""};
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById(k){return nodes[k]}}});
for(const opt of ["adamw","muon"])for(const ref of ["decoded","nv","mx"])
for(const score of ["loss","common","prior","prior_common","late"])
for(const proj of ["o","v"])for(const block of ["0","1","2"])for(const period of ["early","late"]){
 for(const [k,v] of Object.entries({opt,ref,score,proj,block,period}))nodes[k].value=v;
 nodes.training.value=({loss:"delta",common:"mean_abs_delta",prior:"median_norm",prior_common:"p95_norm",late:"clip_rate"})[score];
 nodes.period.onchange();
 assert.equal(nodes.plot.innerHTML.match(/<circle/g).length,27);
 for(const [k,n] of Object.entries({scores:10,stability:10,errors:5,timeline:5}))
   assert.equal(nodes[k].innerHTML.match(/<tr>/g).length,n);
 for(const k of ["plot","scores","stability","errors","timeline"])assert(!/undefined|NaN/.test(nodes[k].innerHTML));
}
"""
    subprocess.run(["node", "-e", code, str(report.ROOT / "index.html")], check=True)
