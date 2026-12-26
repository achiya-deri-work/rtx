"""Score exactly the same hidden targets across packing and batch geometry."""

import pytest
import torch

from benchmarks.e32_masked import IGNORE, MASK
from benchmarks.frozen_mx_shared import TILES, config
from benchmarks.qualify_masked_inference import _route, score, windows
from rtx.routing import BalancedRouter


def test_prefix_count_and_score():
    x = torch.zeros(2, 3, 512, dtype=torch.int64)
    y = torch.full_like(x, IGNORE)
    x[:, 0, :5] = MASK
    y[:, 0, :5] = 5
    x[:, 2, -1] = MASK
    y[:, 2, -1] = 6
    data = torch.stack((x, y), 1)

    def fn(ids):
        logits = torch.zeros(*ids.shape, 258)
        logits[..., 5] = 9.0
        logits[..., MASK] = 100.0
        return logits

    full = score(fn, *windows(data, (3, 512)))
    assert full == score(fn, *windows(data, (1, 512)))
    assert full["targets"] == 12 and full["accuracy"] == pytest.approx(10 / 12)
    short = score(fn, *windows(data, (1, 128)))
    assert short["accuracy"] == 1 and short["targets"] == 10
    data[0, 0, 0, 0] = 1
    with pytest.raises(AssertionError):
        windows(data, (1, 512))


def test_fixed_pool_only():
    router = BalancedRouter(32, 8, top_k=2, backend="torch", dtype=torch.float32)
    router.sample_length = 16
    x = torch.randn(32, 32)
    ids, weights, inv = _route(router, x)
    assert ids.shape == (8, 8)
    torch.testing.assert_close(weights.flatten()[inv].sum(1), torch.ones(len(x)))
    with pytest.raises(ValueError, match="fixed-length"):
        _route(router, x, cu_seqlens=torch.tensor([0, 32]))


@pytest.mark.parametrize("width,hidden", [(512, 512), (768, 512), (768, 768)])
@pytest.mark.parametrize("n", [128, 512, 4096, 8192, 32768])
def test_shared_shapes(width, hidden, n):
    for tile in TILES:
        assert config(n, tile, hidden, width).gate_backend == "prequant"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")
@pytest.mark.parametrize("experts,width", [(32, 512), (128, 768)])
@torch.no_grad()
def test_packed_mx_matches_saved(tmp_path, experts, width):
    from dataclasses import replace
    from types import SimpleNamespace

    import rtx
    from benchmarks.compare_situ_mx import mx_experts
    from benchmarks.packed_transfer_mx import PLANS, MXPool
    from rtx.experimental_mxfp8_glu import saved_situ, saved_situ_experts

    torch.manual_seed(439)

    def weight(*shape):
        return (torch.randn(*shape, device="cuda") * 0.02).bfloat16()

    router = BalancedRouter(width, experts, top_k=4, device="cuda", autotune="off")
    torch.nn.init.normal_(router.projection_weight)
    src = SimpleNamespace(
        router=router,
        gate_up=weight(experts, 256, width),
        down=weight(experts, width, 128),
        shared_gate_up=weight(1024, width),
        shared_down=weight(width, 512),
    )
    mx = MXPool(src, rtx.AutotunePolicy.preset("extensive"), tmp_path)
    sizes = (128, 512, 4096, 8192)
    if experts == 128:
        sizes += (32768,)
    for n in sizes:
        router.sample_length = min(n, 512)
        x = torch.randn(n, width, device="cuda", dtype=torch.bfloat16)
        route = _route(router, x)
        capacity = n * 4 // experts
        ids, weights, inv = route
        assert ids.shape == (experts, capacity)
        assert torch.equal(
            ids.flatten()[inv], torch.arange(n, device=x.device)[:, None].expand(n, 4)
        )
        assert (inv // capacity).sort(1).values.diff(dim=1).min() > 0
        torch.testing.assert_close(
            weights.flatten()[inv].sum(1), torch.ones(n, device=x.device)
        )
        cfg = mx_experts(1, capacity)
        if capacity < 32:
            cfg = replace(cfg, prepared=replace(cfg.prepared, capacity_multiple=32))
        routed = saved_situ_experts(x, src.gate_up, src.down, route, config=cfg)
        shared = torch.cat(
            [
                saved_situ(
                    torch.nn.functional.pad(part, (0, 0, 0, 8192 - len(part))),
                    src.shared_gate_up,
                    src.shared_down,
                )[: len(part)]
                for part in x.split(8192)
            ]
        )
        expected = (routed + shared.float()).bfloat16()
        for plan in PLANS:
            torch.testing.assert_close(
                mx.apply_plan(x, *route, plan), expected, rtol=0, atol=0
            )


def test_inference_archive(tmp_path):
    import json

    from benchmarks.report_masked_inference import ROOT, report

    for source in ROOT.glob("*.json"):
        (tmp_path / source.name).symlink_to(source.resolve())
    report(tmp_path)
    for table in ("paired.csv", "quota.csv"):
        assert (tmp_path / table).read_bytes() == (ROOT / table).read_bytes()
    for board in (0, 1):
        cold, hot = [
            json.loads((ROOT / f"shorttune{board}.{tag}.json").read_text())
            for tag in ("cold", "hot")
        ]
        assert cold.pop("setup_s") > 0 and hot.pop("setup_s") > 0
        assert cold == hot
        assert cold["cache"] and cold["held_hash"]
        assert cold["winner"]["segmented"] and cold["threshold"] == 512
        assert 0 < cold["ms"]["True"] < cold["ms"]["False"]
        assert (
            cold["meta"]
            == json.loads((ROOT / f"maskedqual{board}.timed.json").read_text())["meta"]
        )
