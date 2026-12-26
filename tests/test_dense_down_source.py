"""Check SiTU reconstruction and tighter NVFP4 scaling in isolation."""

import json
from hashlib import sha256

import pytest
import torch

from benchmarks import report_partner_source as report

ROOT = report.DEFAULT.parent / "down"
gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_archive(tmp_path):
    for ext in ("json", "npz"):
        for path in ROOT.glob(f"*.{ext}"):
            (tmp_path / path.name).symlink_to(path.resolve())
    report.report(tmp_path, down=True)
    for name in ("scores.csv", "replay.csv", "operands.csv"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()


def test_timings():
    from benchmarks import compare_down_source as bench

    for i, opt in enumerate(report.audit.phase.OPTS):
        record = json.loads((ROOT / f"gpu{i}.json").read_bytes())
        report.check_sources(
            record["source"], (*report.DOWN_STUDY, "compare_down_source.py")
        )
        plan = report.audit.phase.ROOT / "d512" / "plans.json"
        assert record["plan"] == sha256(plan.read_bytes()).hexdigest()
        assert (
            record["device"]
            == json.loads((ROOT / f"{opt}741_nn.json").read_bytes())["device"]
        )
        assert tuple(record["shape"]) == bench.shape and len(record["checks"]) == 3
        assert record["times"] == bench.score(record["rows"])


def _decode(q, s, f):
    h, m2 = q.shape
    m = 2 * m2
    codes = torch.stack((q & 15, q >> 4), -1).view(h, m // 16, 16).long()
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=q.device)
    scale = (
        s.float()
        .view(h // 128, m // 128, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(h, m // 16, 1)
    )
    return torch.where(codes < 8, 1.0, -1.0) * table[codes % 8] * scale * f


def _fit_loss(z, f):
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=z.device)
    errors = []
    for top in (4, 6):
        scale = (z.abs().amax(-1, keepdim=True) / (f * top)).clamp(1 / 64, 448).to(
            torch.float8_e4m3fn
        ).float() * f
        errors.append(
            (z.abs().unsqueeze(-1) - scale.unsqueeze(-1) * table)
            .square()
            .amin(-1)
            .sum(-1)
        )
    return torch.minimum(*errors)


@gpu
@pytest.mark.parametrize("tight", [False, True])
def test_rotated_z(tight):
    from benchmarks import dense_down_source as src
    from rtx.models.decoder import situ_glu

    torch.manual_seed(743)
    m, h = 384, 256
    gu = torch.randn(m, h, 2, device="cuda", dtype=torch.bfloat16)
    gu[:32] = 0
    gu[:16, :64] = 1024
    gu[32:128] *= 0.0625
    pre = gu.view(m // 8, 8, h // 8, 8, 2).transpose(1, 2).contiguous().view(m, 2 * h)
    f = torch.full((1,), 1 / 16, device="cuda")
    signs = torch.rand(128, device="cuda")
    signs[:16] = 1
    tmp = torch.ones(128, m // 16, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(m, 128, device="cuda", dtype=torch.bfloat16)
    inputs = [x, f, f, signs, tmp, f, torch.rand_like(tmp, dtype=torch.float32)]
    out = src.pair(inputs, [pre, *inputs[1:]], tight)
    factor = 0.25 if tight else 2.0
    assert out[3][1] == 2.0 and out[7][1] == factor
    got = _decode(out[4], out[5], factor)
    z = situ_glu(*gu.float().unbind(-1)) * torch.where(
        signs.repeat(m // 128)[:, None] < 0.5, -1.0, 1.0
    )
    had = torch.ones(1, 1, device="cuda")
    for _ in range(4):
        had = torch.kron(had, torch.tensor([[1.0, 1.0], [1.0, -1.0]], device="cuda"))
    ref = z.T.reshape(h, m // 16, 16) @ had * 0.25
    assert ref.abs().amax() == 400
    assert not got[:, 1].count_nonzero()
    torch.testing.assert_close(
        (ref - got).square().sum(-1), _fit_loss(ref, factor), rtol=2e-4, atol=2e-6
    )


@gpu
def test_down_only_eager():
    from benchmarks import compare_down_source as bench
    from benchmarks import dense_down_source as src

    plan = src.eden.SiTUSchedule(
        **json.loads((report.audit.phase.ROOT / "d512" / "plans.json").read_bytes())[
            "situ"
        ]["nv"]
    )
    args, _, _, dy = bench.bench.inputs(bench.shape)
    with src.study():
        for mode in src.MODES[:-1]:
            torch.cuda.manual_seed(741)
            y = src.situ(*args, plan, mode)
            g = torch.autograd.grad(y, args, dy)
            if mode == "nn":
                ref = y, g, torch.cuda.get_rng_state()
                continue
            assert torch.equal(y, ref[0]) and torch.equal(
                torch.cuda.get_rng_state(), ref[2]
            )
            assert all(
                torch.equal(x, r) for x, r in zip(g[:2], ref[1][:2], strict=True)
            )
            assert g[2].isfinite().all() and not torch.equal(g[2], ref[1][2])


def test_interleaved_mx():
    from benchmarks import qualify_down_source as direct

    for i in (0, 1):
        baseline = json.loads((ROOT / f"gpu{i}.json").read_bytes())
        record = json.loads((ROOT / f"qualify{i}.json").read_bytes())
        for key in ("device", "torch", "plan"):
            assert record[key] == baseline[key]
        report.check_sources(
            record["source"],
            (
                *report.DOWN_STUDY,
                "compare_down_source.py",
                "qualify_down_source.py",
                "compare_fused_situ_eden.py",
            ),
        )
        assert record["ratios"] == direct.ratios(record)
        assert record["labels"][i] == "mx"


def test_updates_against_history():
    from benchmarks import compare_down_updates as updates

    for i, opt in enumerate(report.audit.phase.OPTS):
        ref = report.training(ROOT, opt, 741, down=True)
        doc = json.loads((ROOT / f"update{i}.json").read_bytes())
        native = report.audit.phase.load_pair(report.audit.phase.DEFAULT, opt, 741)[
            "mm"
        ][1]
        ref["mx"] = {"history": native["history"]["A"]}
        for k in ("init", "data", "device", "torch", "seed", "opt"):
            assert doc[k] == native[k]
        report.check_sources(
            doc["source"],
            (
                *report.DOWN_STUDY,
                "compare_down_updates.py",
                "compare_masked_updates.py",
            ),
        )
        for key in updates.OPTIONS:
            assert doc["history"][key] == ref[key]["history"][:524]
        assert [r["step"] for r in doc["checks"]] == [12, 140, 268, 396, 524]
        for group in range(4):
            assert [
                r["key"] for r in doc["rows"] if r["group"] == group
            ] == updates.timing.order(updates.OPTIONS, group, opt == "adamw")
        for pair, stats in doc["pairs"].items():
            left, right = pair.split("_to_")
            assert updates.timing.paired(doc["rows"], left, right) == stats
