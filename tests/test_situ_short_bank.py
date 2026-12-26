"""Small pooled expert plans must preserve the prepacked arithmetic."""

import pytest
import torch

from benchmarks.compare_situ_mx import inputs
from rtx._frozen_situ import ForwardPlan, FrozenNV, _plans
from rtx._short_bank import SHORT_GATES

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@pytest.mark.parametrize(
    "c,k,d,h,eligible",
    [
        (16, 8, 1024, 128, True),
        (1, 1, 128, 128, True),
        (17, 4, 768, 128, True),
        (32, 6, 768, 128, True),
        (48, 8, 1024, 128, True),
        (49, 4, 768, 128, False),
        (4, 4, 768, 256, False),
        (4, 4, 1152, 128, False),
        (4, 16, 768, 128, False),
    ],
)
def test_scope(c, k, d, h, eligible):
    x = torch.empty(64, d, device="meta")
    ids = torch.empty(16, c, device="meta")
    inv = torch.empty(64, k, device="meta")
    plans = _plans(x, ids, inv, h)
    assert plans[0] == ForwardPlan()
    assert [p.gate for p in plans if p.gate in SHORT_GATES] == (
        ["short_direct", "short_wide"] + (["short"] if c <= 16 else [])
        if eligible
        else []
    )


def test_stripe_cache_scope(monkeypatch):
    from types import SimpleNamespace

    from rtx.autotune import frozen_situ

    def inspect(
        module, args, plans, policy, cache, family, workload, *, reference_plan
    ):
        gates = [p.gate for p in plans]
        assert ("direct_input" in workload) == ("short_direct" in gates)
        return workload.get("short_slots"), gates

    monkeypatch.setattr(frozen_situ, "select_frozen", inspect)

    def key(c, experts=32):
        tokens = experts * c // 4
        x = torch.empty(tokens, 512, device="meta")
        ids = torch.empty(experts, c, device="meta")
        inv = torch.empty(tokens, 4, device="meta")
        return frozen_situ.select_plan(
            SimpleNamespace(), (x, ids, ids, inv), _plans(x, ids, inv), 0, None, None
        )

    assert key(16) == (16, ["tma", "short_wide", "short", "pingpong", "register"])
    assert key(32) == (48, ["tma", "short_wide", "register", "pingpong"])
    assert key(48)[0] == 48
    assert key(49) == (None, ["tma", "register", "pingpong"])
    assert key(13)[1][1:4] == ["short_direct", "short_wide", "short"]
    assert key(31)[1][1:3] == ["short_direct", "short_wide"]
    assert key(31, 80) == key(32)


@gpu
@pytest.mark.parametrize(
    "n,d,offset", [(1, 128, 0), (63, 384, 1), (192, 768, 0), (511, 1024, 1)]
)
@torch.inference_mode()
def test_direct_pack(n, d, offset):
    from rtx._frozen_banks import _bank_peaks
    from rtx._frozen_situ import _pad, _prepare
    from rtx._short_bank import short_input

    x = torch.empty(n * d + offset, device="cuda", dtype=torch.bfloat16)[offset:].view(
        n, d
    )
    banks = [torch.rand(2, device=x.device) for _ in range(2)]
    for compiled in (False, True):
        for scale in (0.0, 1e-23, 1.0, 1e5):
            x.normal_(std=scale)
            a = _pad(x)
            r, f = _bank_peaks(a, banks, compiled)
            q, s = _prepare(a, [f[0, :1], r], "linear_native_row")
            actual = short_input(x, banks, compiled)
            for value, ref in zip(actual, (q, s, r, f), strict=True):
                assert torch.equal(value.view(torch.uint8), ref.view(torch.uint8))
    with pytest.raises(ValueError, match="short frozen"):
        short_input(x.new_empty(513, d), banks, False)


@gpu
@pytest.mark.parametrize(
    "e,c,k,d,square",
    [
        (3, 1, 1, 128, True),
        (8, 7, 2, 384, False),
        (32, 16, 4, 512, True),
        (64, 16, 8, 1024, True),
        (128, 4, 4, 768, True),
        (128, 16, 4, 768, True),
        (3, 17, 1, 128, True),
        (8, 31, 2, 384, False),
        (32, 32, 4, 512, True),
        (36, 33, 6, 768, True),
        (64, 48, 8, 1024, True),
    ],
)
@torch.inference_mode()
def test_live_slots(e, c, k, d, square):
    (x, gu, w, v), ids, inv, _ = inputs((e, c, k, d, 128))
    bank = FrozenNV(gu, w, square_weights=square).eval()

    def run(x, ids, v, inv):
        return tuple(bank(x, ids, v, inv, ForwardPlan(gate)) for gate in SHORT_GATES)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ref = bank(x, ids, v, inv)
        for value in run(x, ids, v, inv):
            assert torch.equal(value, ref)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replay = run(x, ids, v, inv)
        for i, scale in enumerate((0.0, 0.01, 9.0, 1.0)):
            x.normal_(std=scale)
            v.normal_()
            if i == 2:
                ids[0, 0] = -1
                inv[-1, 0] = -1
            if i == 3:
                ids[-1, -1] = len(x)
                inv[0, -1] = e * c
            ref = bank(x, ids, v, inv)
            graph.replay()
            for value in replay:
                assert torch.equal(value, ref)
        stream.synchronize()


@gpu
@torch.inference_mode()
@pytest.mark.parametrize("c", [9, 47])
def test_independent_streams(c):
    (x, g, w, v), ids, inv, _ = inputs((8, c, 2, 256, 128))
    bank = FrozenNV(g, w).eval()
    batch = [torch.randn_like(x) for _ in SHORT_GATES]
    streams = [torch.cuda.Stream() for _ in batch]
    result = []
    for a, stream, gate in zip(batch, streams, SHORT_GATES, strict=True):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            result.append(bank(a, ids, v, inv, ForwardPlan(gate)))
    for a, s, b in zip(batch, streams, result, strict=True):
        torch.cuda.current_stream().wait_stream(s)
        assert torch.equal(b, bank(a, ids, v, inv))


@gpu
@pytest.mark.parametrize(
    "gate,c",
    [(g, 11) for g in SHORT_GATES] + [("short_wide", 33), ("short_direct", 33)],
)
def test_compiled_shared_short(gate, c):
    from types import SimpleNamespace

    from torch.fx.experimental.proxy_tensor import make_fx

    from rtx._frozen_banks import shared_input
    from rtx._frozen_eden import _plans as dense_plans
    from rtx._frozen_situ import FrozenShared

    with torch.no_grad():
        (x, g, w, v), ids, inv, _ = inputs((8, c, 2, 256, 128))
        routed = FrozenNV(g, w)
        shared = FrozenShared(g[0], w[0])
        model = SimpleNamespace(training=False, routed=routed, shared=[shared])
        dense = dense_plans(True, 128)[0]

        def run(x, ids, v, inv):
            return shared_input(model, x, ids, v, inv, ForwardPlan(gate), dense)

        args = (x, ids, v, inv)
        fx = make_fx(run)(*args)
        ns = torch.ops.rtx_experimental
        nodes = [node.target for node in fx.graph.nodes if node.op == "call_function"]
        assert nodes.count(ns.situ_prepare.default) == int(gate != "short_direct")
        assert nodes.count(ns.situ_short_input.default) == int(gate == "short_direct")
        assert nodes.count(ns.situ_short_bank.default) == 1
        assert ns.frozen_native_gather.default not in nodes
        fn = torch.compile(
            run, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        ref = torch.compile(
            lambda a, i, v, m: shared_input(model, a, i, v, m, ForwardPlan(), dense),
            fullgraph=True,
            dynamic=False,
            options={"triton.cudagraphs": False},
        )
        for _ in range(2):
            assert torch.equal(ref(*args), fn(*args))
            x.normal_()
            v.normal_()
        torch.compiler.reset()


@gpu
def test_dispatch_contract():
    from rtx._frozen_situ import _input_factors, _pad, _prepare
    from rtx._short_bank import short_bank, short_input

    with torch.no_grad():
        (x, g, w, v), ids, inv, _ = inputs((8, 5, 2, 256, 128))
        bank = FrozenNV(g, w)
        a = _pad(x)
        r, f = _input_factors(a, bank.outer, False)
        q, s = _prepare(a, [f[:1], r], "linear_native_row")
        args = (
            q,
            s,
            r,
            f,
            bank.g,
            bank.sg,
            bank.b,
            bank.sb,
            ids,
            v.detach(),
            inv,
            True,
        )
        # The schema checker calls allclose on cloned inputs. Torch 2.15
        # lacks CUDA FP8 multiplication. Compare the scale bytes exactly.
        from unittest.mock import patch

        allclose = torch.allclose

        def compare(a, b, *args, **kwargs):
            if a.dtype == b.dtype == torch.float8_e4m3fn:
                return torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            return allclose(a, b, *args, **kwargs)

        with patch.object(torch, "allclose", compare):
            torch.library.opcheck(short_bank, args, test_utils=("test_schema",))
            torch.library.opcheck(short_input, (x.detach(), [bank.outer], False))
        torch.library.opcheck(
            short_bank,
            args,
            test_utils=(
                "test_faketensor",
                "test_aot_dispatch_dynamic",
                "test_autograd_registration",
            ),
        )
        with pytest.raises(ValueError, match="short frozen"):
            short_bank(*args[:8], ids.new_zeros((8, 49)), *args[9:])
        with pytest.raises(ValueError, match="word-aligned"):
            offset = q.new_empty(q.numel() + 1)[1:].view_as(q)
            short_bank(offset, *args[1:])


@pytest.mark.parametrize("index", [0, 1])
def test_archived_results(tmp_path, index):
    import json

    from benchmarks.report_situ_short_bank import check, trial

    root = trial.DEST / "short"
    timings, validation = check(root, index)
    assert len(timings) == 6 and len(validation) == 8
    assert all(t["min"] > 1 for t in timings)
    cold = f"cold{index}.json"
    timing = f"timing{index}.json"
    (tmp_path / cold).write_bytes((root / cold).read_bytes())
    doc = json.loads((root / timing).read_bytes())
    doc["captures"]["512"]["nv"]["loss"] += 0.001
    (tmp_path / timing).write_text(json.dumps(doc))
    with pytest.raises(AssertionError):
        check(tmp_path, index)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("direct", [False, True])
def test_archived_stripe_pairs(index, direct):
    import json
    from pathlib import Path
    from statistics import median

    from benchmarks.compare_situ_backward import ORDERS
    from benchmarks.compare_situ_stripes import DIRECT_SHAPES, SHAPES

    root = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/stripes"
    path = (
        root / f"direct/direct{index}.json" if direct else root / f"stripes{index}.json"
    )
    doc = json.loads(path.read_bytes())
    assert doc["reverse"] is bool(index)
    candidate = "short_direct" if direct else "short_wide"
    for shape, row in zip(
        DIRECT_SHAPES if direct else SHAPES, doc["rows"], strict=True
    ):
        assert tuple(row["shape"]) == shape
        prior = ["tma", "register", "pingpong"]
        if direct:
            assert row["candidate"] == candidate
            prior.append("short_wide")
            if shape[1] <= 16:
                prior.append("short")
        assert (row["tuner"] == candidate) == (row["pairs"]["prior"]["median"] > 1)
        assert row["errors"][candidate] == row["errors"]["tma"]
        assert len(row["errors"]["tma"]) == 3
        for name, choices in (
            ("mx", ("mx0", "mx1")),
            ("prior", prior),
        ):
            assert row["controls"][name] == min(
                choices, key=lambda k: median(row["trials_us"][k])
            )
            pair = row["pairs"][name]
            assert pair["control"] == "AB"[index]
            ratios = []
            for order, group in zip(ORDERS, pair["groups"], strict=True):
                assert group["order"] == order
                for k in "AB":
                    assert len(group[k]) == 4 and all(
                        0 < t < float("inf") for t in group[k]
                    )
                ratios.append(median(group["AB"[index]]) / median(group["BA"[index]]))
            assert ratios == pair["ratios"] and median(ratios) == pair["median"]


@pytest.mark.parametrize("index", [0, 1])
def test_archived_stripe_prefill(index):
    import json
    from pathlib import Path

    from benchmarks.report_trained_moe_prefill import paired

    root = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/stripes"
    cold, warm = [
        json.loads((root / f"prefstrip{step}{index}.json").read_bytes())
        for step in ("cold", "timing")
    ]
    for field in ("shape", "observations", "meta", "router", "source", "policy"):
        assert warm[field] == cold[field]
    assert warm["shape"] == [2, 512] and cold["observations"]
    for name, mode in warm["modes"].items():
        for key in ("hash", "plans", "bytes"):
            assert cold["modes"][name][key] == mode[key]
    assert warm["modes"]["nv"]["hash"] == warm["modes"]["prior"]["hash"]
    for new, old in zip(
        warm["modes"]["nv"]["plans"], warm["modes"]["prior"]["plans"], strict=True
    ):
        assert new["shared"] == old["shared"] and new["reuse"] == old["reuse"]
        assert new["routed"]["1024"]["gate"] == "short_wide"
        assert old["routed"]["1024"]["gate"] == "register"
    assert warm["captures"]["nv"]["targets"] == 524288
    for field in ("loss", "accuracy", "hash", "targets"):
        assert warm["captures"]["nv"][field] == warm["captures"]["prior"][field]
    assert {r["other"] for r in warm["timings"]} == {"prior", "bf16", "mx"}
    assert [paired(r, bool(index)) for r in warm["timings"]] == warm["paired"]
