"""Independent byte windows, one flat routing pool and optimizer update."""

import pytest
import torch


def test_join_windows_preserves_masks_and_positions():
    from benchmarks.train_sparse_mlm import join_windows

    a = (
        torch.arange(6),
        torch.arange(6) + 3,
        torch.arange(3).repeat(2),
        torch.tensor([0, 3, 6], dtype=torch.int32),
    )
    b = (
        torch.arange(4) + 7,
        torch.arange(4) + 9,
        torch.arange(2).repeat(2),
        torch.tensor([0, 2, 4], dtype=torch.int32),
    )
    *values, cu = join_windows(a, b)
    for j, v in enumerate(values):
        assert torch.equal(v[:6], a[j]) and torch.equal(v[6:], b[j])
    assert cu.dtype == torch.int32 and cu.tolist() == [0, 3, 6, 8, 10]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph required")
def test_validation_replay_reads_updated_weights_and_preserves_gradients():
    from benchmarks.train_sparse_mlm import validation_replay

    class Toy(torch.nn.Embedding):
        def forward(self, ids, pos, cu):
            return super().forward(ids)

    with torch.cuda.stream(torch.cuda.Stream()):
        model = Toy(10, 5, device="cuda")
        model.weight.grad = torch.ones_like(model.weight)
        labels = torch.arange(5).repeat(2)
        batch = (torch.arange(10), labels, labels, torch.tensor([0, 5, 10]))
        replay = validation_replay(model, batch)
        with torch.no_grad():
            model.weight.copy_(torch.eye(5, device="cuda").repeat(2, 1))
        for ids in (batch[0], batch[0].roll(1)):
            loss, hits = replay((ids, *batch[1:]))
            logits = model.weight[ids.cuda()]
            torch.testing.assert_close(
                loss, torch.nn.functional.cross_entropy(logits, labels.cuda())
            )
            assert hits.item() == (logits.argmax(-1) == labels.cuda()).sum().item()
            assert (model.weight.grad == 1).all()


@pytest.mark.parametrize("rows,shards", [(15360, 16), (30720, 32)])
def test_native_batch_schedule(rows, shards):
    from rtx.autotune.routing import flat_geometry_opening, make_routing_adapter
    from rtx.routing import _flat_cached_items, _wide_columns

    assert _wide_columns(rows, 60)
    assert not _wide_columns(32769, 60)
    assert not _wide_columns(rows, 65)
    assert not _wide_columns(rows, 32)
    adapter = make_routing_adapter(
        rows, 60, 4, None, device={"multiprocessor_count": 170}
    )
    c = flat_geometry_opening(adapter)[0].config
    assert c.qb_backend == "native_warp_wide" and c.flat_row_backend == "warp_cached"
    assert c.flat_column_shards_forward == c.flat_column_shards_backward == shards
    assert (
        _flat_cached_items(rows, c.forward.threads, c.forward.column_groups, shards) == 120
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX CUDA required")
@pytest.mark.parametrize("rows,shards", [(15360, 16), (30720, 32)])
def test_native_batch_transport(rows, shards):
    from rtx._routing_execution import sinkhorn
    from rtx.routing import RoutingKernelConfig
    from tests.test_routing_execution import _check, _independent_transport

    torch.manual_seed(841)
    c = RoutingKernelConfig(
        flat_row_backend="warp_cached",
        flat_column_shards_forward=shards,
        flat_column_shards_backward=shards,
    )
    x = (torch.randn(rows, 60, device="cuda") * 0.7).requires_grad_()
    g = torch.randn_like(x)
    ref = x.detach().double().requires_grad_()
    expected = _independent_transport(ref, 4, 5)
    y, _ = sinkhorn(x, 4, 5, tuple(c.to_token()))
    (dx,) = torch.autograd.grad(y, x, g)
    (target,) = torch.autograd.grad(expected, ref, g.double())
    _check(y, expected, rtol=5e-5, atol=5e-6)
    _check(dx, target, rtol=5e-4, atol=8e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX CUDA required")
def test_four_window_qb_uses_wide_columns(monkeypatch):
    from rtx import _routing_hard as hard

    threads = []
    quantile = hard.quantile

    def observe(matrix, rank, width, column):
        if column:
            threads.append(width)
        return quantile(matrix, rank, width, column)

    monkeypatch.setattr(hard, "quantile", observe)
    x = torch.rand(30720, 60, device="cuda")
    old = hard._initialize_native(x, 4, 5, "native_warp", 128)
    wide = hard._initialize_native(x, 4, 5, "native_warp_wide", 128)
    assert threads == [128] * 5 + [1024] * 5
    assert all(torch.equal(a, b) for a, b in zip(old, wide, strict=True))


def test_four_windows_preserve_masks_and_boundaries():
    from benchmarks.train_sparse_mlm import join_windows

    windows = [
        (
            torch.arange(i),
            torch.arange(i) - 1,
            torch.arange(i),
            torch.tensor([0, 1, i], dtype=torch.int32),
        )
        for i in (3, 5, 4, 2)
    ]
    merged = join_windows(*windows)
    assert merged[3].tolist() == [0, 1, 3, 4, 8, 9, 12, 13, 14]
    for field in range(3):
        assert torch.equal(merged[field], torch.cat([x[field] for x in windows]))
    assert join_windows(windows[0]) is windows[0]
    assert merged[-1].dtype == torch.int32
    paired = join_windows(join_windows(*windows[:2]), join_windows(*windows[2:]))
    assert all(torch.equal(x, y) for x, y in zip(merged, paired, strict=True))


@pytest.mark.parametrize(
    "requested,windows,sequence,outer,optimizer,expected,wide_qb",
    [
        (None, 1, False, "current", "adamw", "reference", False),
        (None, 2, False, "current", "adamw", "reference", True),
        (None, 4, False, "current", "adamw", "reference", True),
        (None, 1, True, "current", "adamw", "reference", True),
        (None, 4, False, "hybrid", "full_split", "wide", False),
        ("reference", 4, False, "current", "adamw", "reference", False),
        ("compact", 4, False, "hybrid", "adamw", "compact", False),
    ],
)
def test_automatic_qb(requested, windows, sequence, outer, optimizer, expected, wide_qb):
    from types import SimpleNamespace

    from benchmarks.train_sparse_mlm import configure_wide_qb, resolve_execution
    from rtx.routing import BalancedRouter, RoutingKernelConfig

    args = SimpleNamespace(
        execution=requested, windows_per_update=windows, sequence_transport=sequence,
        outer_scales=outer, expert_optimizer=optimizer,
    )
    resolve_execution(args)
    assert (args.execution, args.auto_wide_qb) == (expected, wide_qb)
    if wide_qb:
        from dataclasses import replace

        old = RoutingKernelConfig(qb_backend="native_warp", flat_row_backend="warp")
        r = BalancedRouter(32, 60, top_k=4, config=old, autotune="off")
        before = r._selection_spec
        configure_wide_qb(SimpleNamespace(blocks=[SimpleNamespace(router=r)]))
        assert r.config == replace(old, qb_backend="native_warp_wide")
        assert r._selection_spec != before
