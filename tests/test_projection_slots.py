"""Exercise the one-use store rules and audit the HOME D512 evidence."""

import json
import shutil

import pytest

from benchmarks import report_projection_compact as previous
from benchmarks import report_projection_slots as report


def test_archive(tmp_path):
    tables = report.report()
    assert {k: len(v) for k, v in tables.items()} == {
        "screens": 208,
        "paired": 24,
        "nodes": 12,
    }
    for name, rows in tables.items():
        dst = tmp_path / f"{name}.csv"
        report.write(dst, rows)
        assert dst.read_bytes() == (report.ROOT / dst.name).read_bytes()
    previous.collect(previous.ROOT, tmp_path)
    for name in tables:
        filename = f"{name}.csv"
        assert (tmp_path / filename).read_bytes() == (
            previous.ROOT / filename
        ).read_bytes()


@pytest.mark.parametrize(
    "field", ["plan", "source", "order", "timing", "choice", "node"]
)
def test_reject(tmp_path, field):
    for p in report.ROOT.iterdir():
        if p.suffix == ".json" or p.name.startswith("slttrace"):
            shutil.copyfile(p, tmp_path / p.name)
    if field == "node":
        p = tmp_path / "slttrace0.csv"
        s = p.read_text()
        assert ",70672" in s
        p.write_text(s.replace(",70672", ",54288", 1))
    else:
        p = tmp_path / ("sltlive0.json" if field == "plan" else "sltfinal1.json")
        d = json.loads(p.read_bytes())
        if field == "plan":
            del d["us"]["8_1"][report.BASE]
        if field == "source":
            d["source"]["probe_projection_slots.py"] = "0" * 64
        if field == "order":
            d["reverse"] = not d["reverse"]
        if field == "timing":
            d["results"]["1"]["mx"]["speedup"][0] *= 1.2
        if field == "choice":
            d["choice"]["8"] = d["base"]
        p.write_text(json.dumps(d))
    with pytest.raises(AssertionError):
        report.report(tmp_path)


def test_slots():
    from benchmarks import probe_projection_slots as kernel

    plans = list(kernel.plans())
    assert len(set(plans)) == len(plans) == 52
    for _, loaders, stages, m, n, slots, mode in plans:
        assert loaders == 2 and stages * 18432 + 2 * m * n * slots <= 96 * 1024
        if mode != "ring":
            stores = 128 // m * (128 // n)
            assert stores == slots and 6 + slots <= 16
    for kind in ("first", "independent"):
        with pytest.raises(ValueError):
            kernel.product((2, 2, 2, 64, 64, 2, kind))


def test_disjoint_streams():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120")
    from benchmarks import probe_projection_slots as slots

    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    cases = []
    for stream in streams:
        with torch.cuda.stream(stream):
            x = torch.empty((4096, 512), device="cuda", dtype=torch.bfloat16).zero_()
            w = torch.zeros_like(x[:512])
            specs = (
                slots.BASE,
                (2, 2, 2, 64, 64, 4, "independent"),
                (1, 2, 3, 64, 128, 2, "first"),
            )
            graphs = [slots.build(x, w, spec, 1) for spec in specs]
            cases.append((stream, x, w, graphs))
    torch.cuda.synchronize()
    for iteration in range(4):
        for idx, (stream, x, w, graphs) in enumerate(cases):
            with torch.cuda.stream(stream):
                x.normal_(std=(idx + 1) * (0.1, 0, 1.0, 3.0)[iteration])
                w.normal_(std=0.02)
                for j, (g, out) in enumerate(graphs):
                    out[-1].view(torch.uint8).fill_(j + 1)
                    g.replay()
        for stream, _, _, graphs in cases:
            stream.synchronize()
            for _, out in graphs[1:]:
                for a, b in zip(graphs[0][1], out, strict=True):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
