"""Numerical controls for the E32 backward study."""

import shutil
import subprocess
from unittest.mock import patch

import numpy as np
import pytest
import torch

from benchmarks import masked_e32_periods as runs
from benchmarks import masked_e32_spectrum as spec
from benchmarks import report_masked_e32_periods as audit


def test_schedules():
    assert runs.KEYS == audit.ARMS
    for step in (1, 64, 65, 1500):
        assert runs.flags("early", step) == [step <= 64] * 9
        assert runs.flags("late", step) == [step > 64] * 9
        assert runs.flags("attention", step) == [
            False,
            False,
            True,
            True,
            False,
            False,
            False,
            True,
            True,
        ]
        assert runs.flags("experts", step) == [
            not x for x in runs.flags("attention", step)
        ]
        assert runs.flags("early_out_dx", step) == [False] * 8 + [step <= 64]
        assert runs.flags("early_routed_dw", step) == [step <= 64] + [False] * 8
    for step in (0, 1501):
        with pytest.raises(ValueError):
            runs.flags("early", step)


def test_spectrum():
    assert spec.STEPS == audit.SPECTRUM and spec.STAGES == audit.STAGES
    x = torch.diag_embed(
        torch.tensor([[1.0, 0.05, 0], [0.5, 0.5, 0.5], [0.0, 0.0, 0.0]])
    )
    y = x.clone()
    y[0, 1, 1] = -0.05
    y[1] *= 2
    data, mismatch = spec.decompose(x, y, x, y)
    assert np.isfinite(mismatch).all()
    assert data[0, :, 6].tolist() == [1, 3, 0]
    assert data[0, :, 7].tolist() == [1, 1, 0]
    assert data[0, 0, 5] == pytest.approx(0.01)
    assert data[0, 0, 3] == 0
    assert data[0, 1, 3] == pytest.approx(data[0, 1, 2])
    assert data[1, 1, 2] == 0
    assert data[-2, 0, 2] > data[0, 0, 2]
    assert data[:, 2, :].sum() == 0
    x1 = spec.unit(x)
    torch.testing.assert_close(
        spec.iterate(x1), 3.4445 * x1 - 4.775 * x1.pow(3) + 2.0315 * x1.pow(5)
    )


def test_tables(tmp_path):
    tables = audit.report()
    assert audit.render(tables) == (audit.ROOT / "index.html").read_text()
    for name, size in (
        ("location", 8),
        ("seeds", 60),
        ("summary", 20),
        ("timing", 24),
        ("spectrum", 1080),
    ):
        assert len(tables[name]) == size
        csv = tmp_path / (name + ".csv")
        audit.write(csv, tables[name])
        assert csv.read_bytes() == (audit.ROOT / csv.name).read_bytes()


def test_different_angles_same_length():
    shape = (1, len(audit.trace.STEPS), len(audit.trace.KEYS), 2, 6, 126, 3)
    tr = np.ones(shape)
    tr[..., 2] = 2
    result = list(audit.location("muon", tr))
    assert result[-1]["update_hidden_angular"] == 1
    tr[..., 1] = 4
    tr[..., 2] = 1
    result = list(audit.location("muon", tr))
    assert result[-1]["update_hidden_angular"] == 0


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
@pytest.mark.parametrize("site", ("qkv", "o", "gate", "down"))
def test_scale_bytes(site):
    from benchmarks.verify_situ_streams import Nearest
    from rtx import experimental_direct_projection as direct
    from rtx import experimental_situ_inductor as registered
    from rtx import experimental_situ_moe as moe
    from rtx.kernels import situ_e32

    torch.manual_seed(744)
    seeds = torch.tensor([137], dtype=torch.int64, device="cuda")
    factory = patch.object(situ_e32, "Seeded", lambda base, offset: Nearest(base))

    def full(shape):
        return torch.full(shape, 0.5, device="cuda")

    if site in ("qkv", "o"):
        n = 1536 if site == "qkv" else 512
        y = torch.randn((8192, n), device="cuda", dtype=torch.bfloat16)
        ref = direct._axes_impl(y, full((y.numel() // 8,)), [])
        with factory:
            actual = direct._axes_impl(y, seeds.view(torch.int32), [], seeded=True)
    else:
        gate = site == "gate"
        m = 32768
        n, k = (256, 512) if gate else (512, 128)
        tile = "64x64x256" if gate else "64x32x128"
        q = torch.randint(0, 256, (m, k // 2), device="cuda", dtype=torch.uint8)
        scales = full((m, k // 16)).to(torch.float8_e4m3fn)
        a = torch.rand((32 * n, 64), device="cuda", dtype=torch.bfloat16)
        b = torch.rand(
            (m, 16) if gate else (8192, 32), device="cuda", dtype=torch.bfloat16
        )
        inverse = torch.arange(m, device="cuda").view(4, -1).T.contiguous()
        f = full((1,))
        left = [q, scales, f, full((128,)), a, a.amax().float().view(1)]
        if not gate:
            left.append(full((m,)))
        right = [b, b.amax().float().view(1), f, full((m,)) if gate else inverse]
        expected = moe._reuse_pack(
            [*left[:6], full(a.shape), *left[6:]],
            [*right[:2], full(b.shape), f, *([] if gate else [inverse])],
            32,
            gate,
            True,
            tile,
            False,
        )
        with factory:
            actual = registered._pack(left, right, seeds, 0, gate, tile)
        ref = expected
        if gate:
            # Registered restore also divides by the per-row factor.
            torch.testing.assert_close(actual[-1], (ref[-1].prod() / right[-1]))
            actual, ref = actual[:-1], ref[:-1]
    for a, b in zip(actual, ref, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.skipif(shutil.which("node") is None, reason="Requires Node.js")
def test_selectors():
    script = r"""
const fs=require("fs"),vm=require("vm"),assert=require("assert");
const html=fs.readFileSync(process.argv[1],"utf8");
const fields={};
for(const [k,v] of Object.entries({opt:"muon",read:"delta",step:"late",seed:"all",results:"",plot:"",stages:""}))
    fields[k]={value:v,innerHTML:"",insertAdjacentHTML(_,s){this.innerHTML+=s}};
const scope={document:{getElementById(k){return fields[k]}}};
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],scope);
assert(fields.plot.innerHTML.includes("Routed down"));
assert((fields.step.innerHTML.match(/<option>/g)||[]).length===9);
for(const opt of ["adamw","muon"])for(const read of ["common_delta","delta","late_delta"]){
    fields.opt.value=opt;
    fields.read.value=read;
    fields.read.onchange();
    assert.equal(fields.results.innerHTML.match(/<tr>/g).length,11);
    assert(!/NaN|undefined/.test(fields.results.innerHTML));
}
for(const seed of ["all","741","742","743"])for(const step of ["late","1","32","1500"]){
    fields.seed.value=seed;
    fields.step.value=step;
    fields.step.onchange();
    assert.equal(fields.plot.innerHTML.match(/<circle/g).length,40);
    assert(!/NaN|undefined/.test(fields.stages.innerHTML+fields.plot.innerHTML));
}
"""
    subprocess.run(["node", "-e", script, str(audit.ROOT / "index.html")], check=True)
