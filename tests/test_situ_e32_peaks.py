"""Current-summary peak reduction and E32 candidate legality."""

from itertools import product

import pytest
import torch
from test_situ_eden import gpu

from rtx.autotune.situ_published import PublishedPreparation, _choices
from rtx.experimental_situ_step import _published_peaks


def test_direct_choices():
    plans = _choices(direct=True)
    assert len(set(plans)) == len(plans) == 30
    assert set(plans) == {
        PublishedPreparation(*args)
        for args in product((True, False), range(5), (0, 4, 16))
    }
    assert plans[0] == PublishedPreparation()
    assert {
        (c.reverse, c.early_quarters, c.peak_warps) for c in plans[:10] if c.peak_warps
    } == set(product((True, False), (0, 1), (4, 16)))
    assert all(not p.peak_warps for p in _choices())
    for bad in (-1, True, 4.0, 8, 32):
        with pytest.raises(ValueError):
            PublishedPreparation(peak_warps=bad)


def test_direct_eligibility():
    def tensors(m, d, e):
        return tuple(
            torch.empty(shape, dtype=torch.bfloat16, device="meta")
            for shape in ((m, d), (2 * e * d,), (e * d,))
        )

    for m, d, e in ((4096, 512, 32), (8192, 512, 32)):
        r, f = _published_peaks(*tensors(m, d, e), e, True, 16)
        assert r.shape == (m,) and f.shape == (4,)
    for m, d, e in ((4096, 768, 32), (4096, 512, 16), (2048, 512, 32)):
        with pytest.raises(ValueError, match="Direct peak"):
            _published_peaks(*tensors(m, d, e), e, True, 4)


@gpu
@pytest.mark.parametrize("m", [4096, 8192])
@pytest.mark.parametrize("compiled", [True, False])
def test_peak_replay(m, compiled):
    with torch.cuda.stream(torch.cuda.Stream()):
        args = [
            torch.zeros(s, dtype=torch.bfloat16, device="cuda")
            for s in ((m, 512), (32768,), (16384,))
        ]
        runs = []
        for warps in (4, 16):
            _published_peaks(*args, 32, compiled, warps)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = _published_peaks(*args, 32, compiled, warps)
            runs.append((graph, out))
        for scale in (1.0, 1e-27, 0.0, 1e10, 0.02):
            for i, t in enumerate(args):
                t.normal_(std=scale)
                t.flatten()[-1] = -(i + 10) * scale
            args[0][0].zero_()
            expected = _published_peaks(*args, 32, compiled)
            for graph, actual in runs:
                for t in actual:
                    t.fill_(float("nan"))
                graph.replay()
                for a, b in zip(actual, expected, strict=True):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        if compiled and m == 8192:
            torch.library.opcheck(_published_peaks, (*args, 32, True, 16))


@pytest.mark.parametrize("gpu_id", [0, 1])
def test_selected_plans_replayed(gpu_id):
    import json
    from pathlib import Path
    from statistics import median

    root = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/quant_prep/e32_peaks"

    def load(stem):
        return json.loads((root / f"{stem}{gpu_id}.json").read_text())

    screen, down, finalists, search, reload, paired = map(
        load, ("screen", "down", "finalists", "search", "reload", "paired")
    )
    assert (
        len({d["device"] for d in (screen, down, finalists, search, reload, paired)})
        == 1
    )
    assert search["torch"] == reload["torch"] == paired["torch"]
    assert len(paired["rows"]) == 2
    for r in paired["rows"]:
        idx = r["index"]

        def get(d, i=idx):
            return next(v for v in d.get("results", d.get("rows")) if v["index"] == i)

        assert len(get(screen)["rows"]) == 48 and len(get(down)["rows"]) == 24
        for item in get(screen)["rows"]:
            assert median(item["samples"]) == item["us"]
        cold, warm = get(search), get(reload)
        assert cold["shape"] == warm["shape"] == r["shape"] == get(finalists)["shape"]
        assert len(cold["trials"]) == 10 and warm["trials"] == []
        assert all(t["outcome"]["status"] == "ok" for t in cold["trials"])
        assert r["winner"] == "reloaded"
        assert cold["selected"] == warm["selected"] == r["options"]["reloaded"]
        assert cold["selected"] in [t["config"] for t in cold["trials"]]
        for arm in ("nv", "mx"):
            p = r[arm + "_pair"]
            assert len(p["groups"]) == 4
            for g, ratios, fb in zip(
                p["groups"], p["ratios"], p["fb_ratios"], strict=True
            ):
                a, b = g[arm], g["publish"]
                assert len(a) == len(b) == 4
                assert ratios == [
                    median(x) / median(y) for x, y in zip(zip(*a), zip(*b), strict=True)
                ]
                assert fb == median(t[0] + t[1] for t in a) / median(
                    t[0] + t[1] for t in b
                )
