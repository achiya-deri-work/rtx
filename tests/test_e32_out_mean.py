"""Guard the projection gradient intervention and independent replay summaries."""

import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from benchmarks import report_e32_out_mean as report
from benchmarks import train_e32_out_mean as train


def test_mean_per_sequence_only():
    g = torch.Generator().manual_seed(741)
    dy, dx = torch.randn(2, 16 * 512, 8, generator=g, dtype=torch.bfloat16)
    w = torch.randn(8, 8, generator=g, dtype=torch.bfloat16)

    def correction(y):
        return train.mean.correct(dx, y, w, None, None, None, "target")

    actual = correction(dy)
    direct = dy.double() @ w.double()
    expected = dx.double().view(16, 512, 8) + (direct - dx.double()).view(
        16, 512, 8
    ).mean(1, keepdim=True)
    # FP32 reductions can move values within one BF16 rounding interval.
    torch.testing.assert_close(
        actual.double(), expected.flatten(0, 1), atol=1e-6, rtol=0.004
    )
    dy[11 * 512 : 12 * 512].neg_()
    changed = correction(dy)
    assert torch.equal(actual[: 11 * 512], changed[: 11 * 512])
    assert torch.equal(actual[12 * 512 :], changed[12 * 512 :])
    assert not torch.equal(actual, changed)


@pytest.mark.parametrize("case", ["rng", "control", "order", "data", "policy"])
def test_reject_mismatch(case):
    d = json.loads((report.ROOT / "adamw741.json").read_bytes())
    if case == "rng":
        d["final"]["mean"]["rng"] = "mismatch"
    elif case == "control":
        d["history"]["qko_dx"][12][0] += 0.001
    elif case == "order":
        d["rows"][0], d["rows"][1] = d["rows"][1], d["rows"][0]
    elif case == "data":
        d["meta"]["data"] = "mismatch"
    else:
        d["history"]["pair_mean"][0] = d["history"]["qko_dx"][0]
    with pytest.raises(AssertionError):
        report.verify(d, "adamw", 741)


def test_archive(tmp_path):
    tables = report.report(report.ROOT)
    for name, rows in tables.items():
        path = tmp_path / f"{name}.csv"
        report.write(path, rows)
        assert path.read_bytes() == (report.ROOT / path.name).read_bytes()
    assert report.dashboard(tables) == (report.ROOT / "index.html").read_text()
    for opt in report.OPTS:
        previous = {}
        for i, k in enumerate(report.KEYS[1:]):
            vs = [
                r
                for r in tables["spikes"]
                if r["key"] == k and r["opt"] == opt and r["step"] <= 64
            ]
            assert sum(r["heads"] for r in vs) == 1440
            n = 0
            errors = []
            for s in report.SEEDS:
                with np.load(report.ROOT / f"{opt}{s}.npz", allow_pickle=False) as f:
                    a = f["data"].astype(float)
                    fields = json.loads(f["metadata"].item())["fields"]
                ref, trial, _ = np.moveaxis(a[:10, i, 0, :, 16:24], -1, 0)
                n += np.count_nonzero(trial > 1.1**2 * ref)
                rows = a[-11:, i, fields.index("update"), :, 16:24].sum(axis=(1, 2))
                errors.extend(np.sqrt(rows[:, 2] / rows[:, 0]))
            assert n == sum(r["over_110"] for r in vs)
            (row,) = [
                r
                for r in tables["stages"]
                if (r["opt"], r["window"], r["stage"], r["role"], r["key"])
                == (opt, "late", "update", "v", k)
            ]
            assert row["states"] == 33
            assert row["relative"] == pytest.approx(np.median(errors))
            previous[k] = np.asarray(errors)
            if k in ("mean", "pair_mean"):
                base = "nv" if k == "mean" else "qko_dx"
                delta = previous[k] - previous[base]
                assert row["without_mean"] == base
                assert row["mean_improved"] == (delta < 0).sum()
                assert row["mean_delta_pp"] == pytest.approx(100 * np.median(delta))


def test_matched_time():
    for opt in report.OPTS:
        for s in report.SEEDS:
            d = json.loads((report.ROOT / f"{opt}{s}.json").read_bytes())
            rows = list(report.clock(report.ROOT, opt, s, d))
            assert len(rows) == 16
            for row in rows:
                speed = d["pairs"]["mx_to_" + row["key"]]["speed"]
                budget = (row["step"] - 12) / speed
                assert row["mx_step"] - 13 < budget <= row["mx_step"] - 12


@pytest.mark.skipif(shutil.which("node") is None, reason="Requires Node.js")
def test_dashboard():
    code = """
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(process.argv[1],"utf8");
const nodes={};
for(const [k,value] of Object.entries({opt:"muon",read:"loss",role:"v",table:"",grad:"",plot:"",check:"",clock:""}))nodes[k]={value,innerHTML:""};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document:{getElementById(k){return nodes[k]}}});
for(const opt of ["muon","adamw"])for(const f of ["loss","common"])for(const r of ["q","k","v","o","routed","shared","hidden"]){
 nodes.opt.value=opt;nodes.read.value=f;nodes.role.value=r;nodes.opt.onchange();
 for(const k of ["plot","table","check","grad","clock"])assert(!/undefined|NaN|Infinity/.test(nodes[k].innerHTML));
 assert.equal(nodes.clock.innerHTML.match(/<tr>/g).length,5);
 assert.equal(nodes.table.innerHTML.match(/<tr>/g).length,6);
 assert.equal(nodes.grad.innerHTML.match(/<tr>/g).length,5);
 assert.equal(nodes.check.innerHTML.match(/<tr>/g).length,6);
 assert.equal(nodes.plot.innerHTML.match(/<circle/g).length,15);
}
"""
    subprocess.run(["node", "-e", code, str(report.ROOT / "index.html")], check=True)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
def test_gpu_switch():
    from benchmarks import trace_e32_out_mean as trace

    gen = torch.Generator(device="cuda").manual_seed(901)
    x, dy = torch.randn(
        2, 8192, 512, device="cuda", generator=gen, dtype=torch.bfloat16
    ).unbind()
    w = (torch.randn(512, 512, device="cuda", generator=gen) * 0.02).bfloat16()
    x.requires_grad_()
    w.requires_grad_()
    plan = (
        "pipe1_joint_8_1_ping_128_128_128_4_64_32_4_1_1_0",
        "plain",
        "64x64",
        "dw_first",
    )
    with torch.random.fork_rng(devices=[0]):
        rng = torch.cuda.get_rng_state()
        y = train.direct.direct_projection(
            x, w, fwd=plan[0], dx=plan[1], dw=plan[2], parallel=plan[3]
        )
        dx, dw = torch.autograd.grad(y, (x, w), dy)
        end = torch.cuda.get_rng_state()

        def mean(t):
            return t.view(16, 512, 512).float().mean(1)

        target = mean(dy) @ w.float()
        expected = (
            dx.float() + (target - mean(dx)).repeat_interleave(512, 0)
        ).bfloat16()
        assert (mean(expected) - target).norm() < (mean(dx) - target).norm()
        for flag in (None, False, True):
            torch.cuda.set_rng_state(rng)
            if flag is None:
                result = train.CorrectO.apply(x, w, plan)
            else:
                result = trace.Switch.apply(
                    x, w, plan, torch.tensor(flag, device="cuda")
                )
            a, b = torch.autograd.grad(result, (x, w), dy)
            assert torch.equal(y, result) and torch.equal(b, dw)
            assert torch.equal(a, dx if flag is False else expected)
            assert torch.equal(torch.cuda.get_rng_state(), end)
