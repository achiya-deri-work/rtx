"""Validate independent V selection, matched interventions and paired estimates."""

import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from benchmarks import e32_v_weight as run
from benchmarks import report_e32_v_weight as audit


@pytest.mark.parametrize("key", audit.KEYS)
def test_row_split(key):
    assert run.flags(key) == audit.mask(key)
    x = torch.arange(24, dtype=torch.float32).view(12, 2).requires_grad_()
    bits = torch.tensor(run.flags(key)[:3]).repeat_interleave(4)[:, None]
    a, b = run.study.Fork.apply(x, bits)
    assert torch.equal(a, b) and torch.equal(a, x)
    ((a * 2).sum() + (b * 7).sum()).backward()
    expected = torch.tensor(
        [7 if letter in key and key != "nv" else 2 for letter in "qkv"]
    )
    assert torch.equal(x.grad, expected[:, None, None].expand(3, 4, 2).reshape(12, 2))


def test_conditional():
    d = {}
    for k in audit.KEYS:
        q, _, v, o = map(int, audit.mask(k))
        d[k] = dict.fromkeys(audit.COLS, 3 * q + 5 * v - 7 * o + 13 * v * o)
    rows = {(r["site"], r["background"]): r["delta"] for r in audit.effects(d)}
    assert len(rows) == 15
    assert rows["v", "nv"] == 5 and rows["v", "o"] == 18 and rows["v", "mean"] == 11.5
    assert rows["o", "mean"] == -0.5 and rows["qk", "mean"] == 3


@pytest.mark.parametrize(
    "field",
    ["cross", "expert", "reference", "checks", "logs", "source", "seed", "axes"],
)
def test_bad_replay(field):
    opt, seed = "muon", 741
    old, _, ref = audit.trace.read(audit.trace.ROOT, opt, seed)
    with np.load(audit.ROOT / f"{opt}{seed}.npz", allow_pickle=False) as f:
        data = f["data"].astype(float)
        info = json.loads(f["metadata"].item())
    j = audit.KEYS.index("v")
    if field == "cross":
        data[10, j, 0, 2, 2, 1] += 1.0
    if field == "expert":
        data[1, j, 0, 3, 32, 1] += 1.0
    if field == "reference":
        data[2, j, 1, 5, 10, 0] += 1.0
    if field == "checks":
        info["steps"][3] = 11
    if field == "logs":
        info["logs"][4]["v"][0] += 0.001
    if field == "source":
        info["source"]["e32_v_weight.py"] = "0" * 64
    if field == "seed":
        info["meta"]["seed"] += 1
    if field == "axes":
        info["keys"][j] = "qk"
    with pytest.raises(AssertionError):
        audit.verify_replay(data, info, old, ref)


@pytest.mark.parametrize(
    "field", ["rng", "flags", "holdout", "first", "history", "trace", "label"]
)
def test_bad_run(tmp_path, field):
    stem = "muon741"
    for p in audit.ROOT.glob(f"{stem}*"):
        if p.name != stem + "_v.json":
            (tmp_path / p.name).symlink_to(p.resolve())
    path = audit.ROOT / (stem + "_v.json")
    doc = json.loads(path.read_bytes())
    if field == "rng":
        doc["rng"] = "0" * 64
    if field == "flags":
        doc["flags"][0] = True
    if field == "holdout":
        doc["extra"]["targets"] -= 1
    if field == "first":
        doc["history"][0][2] += 0.01
    if field == "history":
        doc["history"][35][0] = float("nan")
    if field == "trace":
        doc["replay"] = "0" * 64
    if field == "label":
        doc["key"] = "qkv"
    (tmp_path / path.name).write_text(json.dumps(doc))
    with pytest.raises(AssertionError):
        audit.read(tmp_path, "muon", 741)


def test_archive(tmp_path):
    t = audit.report()
    assert {k: len(v) for k, v in t.items()} == {
        "seeds": 54,
        "checks": 270,
        "stages": 1056,
        "summary": 18,
        "contrasts": 90,
        "effects": 30,
    }
    for name, rows in t.items():
        path = tmp_path / f"{name}.csv"
        audit.write(path, rows)
        assert path.read_bytes() == (audit.ROOT / path.name).read_bytes()
    assert audit.render(t) == (audit.ROOT / "index.html").read_text()


@pytest.mark.skipif(shutil.which("node") is None, reason="Requires Node.js")
def test_dashboard():
    code = r"""
const vm=require("vm"),fs=require("fs"),assert=require("assert");
const html=fs.readFileSync(process.argv[1],"utf8");
const nodes={};
for(const [k,v] of Object.entries({opt:"muon",metric:"delta",site:"v",window:"late",stage:"update",state:"",plot:"",pairs:""}))
 nodes[k]={value:v,innerHTML:""};
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{document:{getElementById(k){return nodes[k]}}});
for(const opt of ["adamw","muon"])for(const metric of ["delta","common_delta","late_delta"])
for(const site of ["qk","v","o"])for(const window of ["early","late"])
for(const stage of ["raw","clip","moment","update","visible"]){
 for(const [k,v] of Object.entries({opt,metric,site,window,stage}))nodes[k].value=v;
 nodes.site.onchange();
 assert.equal(nodes.plot.innerHTML.match(/<circle/g).length,24);
 assert.equal(nodes.pairs.innerHTML.match(/<tr>/g).length,6);
 assert.equal(nodes.state.innerHTML.match(/<tr>/g).length,9);
 for(const k of ["pairs","state","plot"])assert(!/undefined|NaN/.test(nodes[k].innerHTML));
}
"""
    subprocess.run(["node", "-e", code, str(audit.ROOT / "index.html")], check=True)
