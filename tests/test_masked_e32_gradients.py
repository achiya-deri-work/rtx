"""Guards for the E32 backward and next-batch routing diagnostics."""

import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks import masked_e32_gradients as study
from benchmarks import report_e32_gradient_outcomes as outcomes
from benchmarks import report_masked_e32_gradients as audit
from benchmarks import route_masked_e32_gradients as follow
from benchmarks import trace_masked_e32_gradients as replay


def test_site_partition():
    assert replay.STEPS == audit.STEPS
    assert replay.KEYS == audit.KEYS
    assert set(outcomes.NEXT) == set(follow.MODES) | {"all"}
    assert list(map(sum, map(study.mask, study.SITES))) == [1] * 9
    assert np.array_equal([study.mask(k) for k in study.SITES], np.eye(9))
    assert study.mask("dx") == [False] * 4 + [True] * 5
    assert study.mask("dw") == [True] * 4 + [False] * 5
    with pytest.raises(ValueError):
        study.mask("other")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_backward_switch(dtype):
    x = torch.arange(1, 5, dtype=dtype, requires_grad=True)
    for select in (False, True):
        nv, mx = study.Fork.apply(x, torch.tensor(select))
        y = study._Value.apply(nv**2, mx * 3)
        assert torch.equal(y, x**2)
        (g,) = torch.autograd.grad(y.sum(), x)
        assert torch.equal(g, torch.full_like(x, 3) if select else x * 2)


def test_logical_rows():
    shapes = (
        (1536, 8),
        (512, 8),
        (1024, 8),
        (512, 8),
        (32, 256, 8),
        (32, 8, 128),
        (64, 8),
        (32, 64),
    )
    values = []
    for block in range(6):
        for i, (dimensions, count) in enumerate(zip(shapes, replay.SIZES, strict=True)):
            indices = torch.arange(count) + block * 126 + sum(replay.SIZES[:i])
            values.append(
                indices[:, None]
                .expand(-1, int(np.prod(dimensions)) // count)
                .reshape(dimensions)
            )
    flat = torch.cat([v[:, :, 0] for v in replay.pack(values)], 1)
    assert torch.equal(flat, torch.arange(6 * 126).view(6, 126))
    for key, offset in (("routed_gate", 28), ("routed_up", 29), ("routed_down", 92)):
        step = 1 if key == "routed_down" else 2
        assert torch.equal(flat[0, audit.SLICES[key]], offset + torch.arange(32) * step)
    p = torch.tensor([[[1.0, 2.0]]])
    assert replay.stats([p], [p + 1]).tolist() == [[[5, 13, 2]]]


def test_route_sets_ignore_slots_and_detect_reassignment():
    # Eight token groups, each served by four experts.
    ids = torch.arange(8192).view(8, 1024).repeat_interleave(4, 0)
    bank = SimpleNamespace(
        last_ids=ids, last_scores=torch.full_like(ids, 0.25, dtype=torch.float32)
    )
    arm = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=bank)] * 6))
    a = follow.snapshot(arm)
    bank.last_ids = ids.flip(1)
    b = follow.snapshot(arm)
    mask = torch.arange(8192) < 1232
    assert torch.equal(follow.measure(a, b, mask)[:, :6], torch.zeros(6, 6))
    bank.last_ids = ids.clone()
    bank.last_ids[[0, 8]] = ids[[8, 0]]
    c = follow.snapshot(arm)
    stats = follow.measure(a, c, mask)
    assert stats.tolist() == [[2048, 0, 2048, 1024, 1024, 256, 2048]] * 6
    bank.last_ids[0, 0] = bank.last_ids[0, 1]
    with pytest.raises(AssertionError):
        follow.snapshot(arm)


def test_raw_splice_guards():
    x, _, _ = audit.read(audit.ROOT, "muon", 741)
    x[0, audit.KEYS.index("routed_dw"), 0, 0, 24, 1] += 1
    with pytest.raises(AssertionError):
        audit.check_switches(x)


def test_rebuild(tmp_path):
    for suffix in ("npz", "json"):
        files = list(audit.ROOT.glob("*." + suffix))
        assert len(files) == (6 if suffix == "npz" else 54)
        for file in files:
            (tmp_path / file.name).symlink_to(file.resolve())
    rows = outcomes.report(tmp_path)
    assert len(rows["seeds"]) == 48
    assert len(rows["targets"]) == 900
    assert len(rows["routing"]) == 10500
    for file in (*audit.ROOT.glob("*.csv"), audit.ROOT / "index.html"):
        assert (tmp_path / file.name).read_bytes() == file.read_bytes()


@pytest.mark.skipif(shutil.which("node") is None, reason="Requires Node.js")
def test_dashboard():
    code = r"""
const fs=require("fs"),vm=require("vm"),assert=require("assert");
const page=fs.readFileSync(process.argv[1],"utf8");
const selects=Array.from(page.matchAll(/<select id="(.*?)">([\s\S]*?)<\/select>/g));
const names=selects.map(s=>s[1]);
const options=selects.map(s=>Array.from(s[2].matchAll(/value="(.*?)"/g),m=>m[1]));
const nodes=Object.fromEntries(names.concat(["scores","roles","switches","depth","depthhint"]).map(n=>[n,{addEventListener(e,f){this.change=f;}}]));
names.forEach((n,i)=>nodes[n].value=options[i][0]);
const script=page.match(/<script>([\s\S]*?)<\/script>/)[1];
vm.runInNewContext(script,{document:{getElementById:n=>nodes[n],querySelectorAll:()=>names.map(n=>nodes[n])}});
let count=0;
function walk(i){
 if (i<names.length) {
   for (const v of options[i]) {nodes[names[i]].value=v; walk(i+1);}
 } else {
   nodes.opt.change();
   for(const [n,k] of Object.entries({scores:8,roles:11,switches:9,depth:6})){
     const table=nodes[n].innerHTML;
     assert(!/undefined|NaN|Infinity/.test(table));
     assert.strictEqual((table.match(/<tr class=/g)||[]).length,k);
     const cols=(table.match(/<th>/g)||[]).length;
     assert.strictEqual((table.match(/<td>/g)||[]).length,cols*k);
   }
   count++;
 }
}
walk(0);console.log(JSON.stringify(count));
"""
    res = subprocess.run(
        ["node", "-e", code, str(audit.ROOT / "index.html")],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(res.stdout) == 132
