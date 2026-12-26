"""Projection-only switches, independent column lattice and full-run guards."""

import json
import shutil
import subprocess

import pytest
import torch

from benchmarks import masked_e32_projections as splits
from benchmarks import report_e32_projection_fit as audit
from benchmarks.reference_ms_eden import fp4_rne


def test_projection_split():
    q, o = map(splits.flags, splits.KEYS)
    assert [i for i, x in enumerate(q) if x] == [2, 7]
    assert [i for i, x in enumerate(o) if x] == [3, 8]
    assert [a or b for a, b in zip(q, o, strict=True)] == splits.periods.flags(
        "attention", 1
    )
    with pytest.raises(ValueError):
        splits.flags("all")


def refit(x, outer):
    def rounded(s):
        return (s / outer).clamp(2.0**-6, 448).to(torch.float8_e4m3fn).float() * outer

    init = rounded(
        x.abs().amax(-1, keepdim=True) / x.new_tensor([6.0, 4.0]).view(2, 1, 1)
    )
    q = fp4_rne(x * init.reciprocal())
    scale = rounded(
        (x * q).sum(-1, keepdim=True) / q.square().sum(-1, keepdim=True).clamp_min(0.25)
    )

    def err(s):
        return (x - q * s).square().sum(-1).amin(0)

    return err(init), err(scale)


def test_refit():
    x = torch.randn(512, 16, generator=torch.Generator().manual_seed(741))
    x[:2] = 0
    x[2:4] *= 100
    x[4:6] *= 1e-7
    base, fit = refit(x, 1 / 128)
    assert (fit <= base + 1e-6).all()
    assert fit.sum() < base.sum()


def decode(q, s, outer):
    r, n = q.shape
    raw = torch.stack((q & 15, q >> 4), -1).long().reshape(-1, 16)
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=q.device)
    values = table[raw % 8] * torch.where(raw < 8, 1.0, -1.0)
    scales = (
        s.float()
        .view(r // 128, n // 64, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(-1, 1)
    )
    return values * (scales * outer)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
@pytest.mark.parametrize("n", [512, 1536])
def test_columns(n):
    from benchmarks import e32_projection_fit as fit

    torch.manual_seed(741)

    def source(rows, scale):
        t = (torch.randn(rows, 512, device="cuda") * scale).bfloat16()
        t[:16] = 0
        t[16:32] *= 100
        t[32:48] *= 1e-6
        return t

    x, w = source(1024, 1), source(n, 0.02)
    y = torch.randn(1024, n, device="cuda").bfloat16()
    seed = torch.tensor([987, 732], device="cuda", dtype=torch.int32)

    def pack():
        return fit.direct._axes_impl(y, seed, [x, w], seeded=True)

    base = pack()
    with fit.specialize("columns") as counts:
        changed = pack()
    assert counts == {"columns": 1}
    for left, right in zip(base[:6], changed[:6], strict=True):
        assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))
    for t, i, outer in ((x, 6, 1 / 128), (w, 8, 1 / 1024)):
        v = t.T.float().reshape(-1, 16)
        old, new = refit(v, outer)
        for data, ref in ((base, old), (changed, new)):
            z = decode(*data[i : i + 2], outer)
            e = (v - z).square().sum(-1)
            torch.testing.assert_close(e, ref, atol=1e-8, rtol=2e-4)
        assert new.sum() < old.sum()


def test_archive(tmp_path):
    tables = audit.report()
    assert audit.render(tables) == (audit.ROOT / "index.html").read_text()
    assert {k: len(rows) for k, rows in tables.items()} == {
        "seeds": 78,
        "summary": 26,
        "groups": 192,
        "timings": 16,
        "memory": 16,
        "interactions": 24,
        "local": 180,
        "norms": 312,
    }
    for name, rows in tables.items():
        csv = tmp_path / (name + ".csv")
        audit.write(csv, rows)
        assert csv.read_bytes() == (audit.ROOT / csv.name).read_bytes()


def test_reject_mismatched_capture(tmp_path):
    opt, seed = "adamw", 741
    filename = f"stack_{opt}{seed}.json"
    for f in audit.ROOT.glob(f"*{opt}{seed}*.json"):
        if f.name != filename:
            (tmp_path / f.name).symlink_to(f.resolve())
    doc = json.loads((audit.ROOT / filename).read_bytes())
    doc["history"]["out"][100][0] += 0.01
    (tmp_path / filename).write_text(json.dumps(doc))
    with pytest.raises(AssertionError):
        audit.evaluate(tmp_path, opt, seed)
    rows = doc["rows"]
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(AssertionError):
        list(audit.times(doc, opt, seed))


@pytest.mark.skipif(shutil.which("node") is None, reason="Requires Node.js")
def test_dashboard():
    code = r"""
const fs=require("fs"),vm=require("vm"),assert=require("assert");
const html=fs.readFileSync(process.argv[1],"utf8");
const fields={};
for(const [k,v] of Object.entries({opt:"muon",read:"delta",span:"late",role:"v",plot:"",times:"",results:""}))
    fields[k]={value:v,innerHTML:""};
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],
  {document:{getElementById(k){return fields[k]}}});
for(const opt of ["adamw","muon"])for(const read of ["common_delta","delta","late_delta"])
for(const role of ["o","v","hidden"])for(const span of ["early","late"]){
    for(const [k,v] of Object.entries({opt,read,role,span})) fields[k].value=v;
    fields.span.onchange();
    assert.equal(fields.results.innerHTML.match(/<tr>/g).length,14);
    assert.equal(fields.times.innerHTML.match(/<tr>/g).length,9);
    assert.equal(fields.plot.innerHTML.match(/<rect/g).length,12);
    assert(!/NaN|undefined/.test(fields.results.innerHTML+fields.times.innerHTML+fields.plot.innerHTML));
}
"""
    subprocess.run(["node", "-e", code, str(audit.ROOT / "index.html")], check=True)
