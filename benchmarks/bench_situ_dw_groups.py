"""Screen expert-local dW preparation and GEMMs with real SiTU backward operands."""

import argparse
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx import experimental_situ_eden as eden
from rtx.kernels.situ_eden import prepare

from .compare_situ_backward import ORDERS
from .compare_situ_experts import SiTUExpertSchedule, build, sample

PLANS = Path("docs/situ_experts/backward/optimized/paired.json")


@torch.library.custom_op(
    "rtx_study::situ_group_dw", mutates_args=(), device_types="cuda"
)
def group_dw(
    a: torch.Tensor,
    tmp: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    f: torch.Tensor,
    signs: torch.Tensor,
    maximum: torch.Tensor,
    coins: torch.Tensor,
    weights: torch.Tensor | None,
    experts: int,
    cols: int,
    vpl: int,
    pack: bool,
    k128: bool,
    group: int,
) -> torch.Tensor:
    """Use the same expert-axis slices for A, the partner and the global RNG draws."""
    from rtx.configs.nvfp4 import NVFP4Problem
    from rtx.configs.pingpong import pingpong_config
    from rtx.fp4 import _packed_fp4_view
    from rtx.kernels.mxfp8_saved import launch
    from rtx.kernels.nvfp4_gemm import compile_nvfp4_grouped_gemm

    reverse = group < 0
    group = abs(group)
    if not 1 < group <= experts or experts % group == 1:
        raise ValueError("Use groups of at least two experts")
    m, n, k = a.shape[0] // experts, q.shape[1] * 2, a.shape[1] * 2
    eden._aligned(experts * m, n, k)
    eden._aligned(experts * k, n)
    if (cols, vpl) not in eden._TILES.values():
        raise ValueError("Unknown partner tile")
    args = [a, tmp, q, s, f, signs, maximum, coins]
    scalar = ((1,), torch.float32)
    specs = [
        ((experts * m, k // 2), torch.uint8),
        ((experts * m, k // 16), torch.bfloat16),
        ((experts * k, n // 2), torch.uint8),
        ((experts * k, n // 16), torch.float8_e4m3fn),
        scalar,
        ((128,), torch.float32),
        scalar,
        ((experts * m, k // 16), torch.float32),
    ]
    if weights is not None:
        args.append(weights)
        specs.append(((experts * k,), torch.float32))
    eden._check_buffers(a.device, args, specs)
    if a.data_ptr() % 16 or q.data_ptr() % 4:
        raise ValueError("Misaligned operands")
    out = a.new_empty((experts * m, n), dtype=torch.bfloat16)
    b, sb = eden._alloc(a, group * n, k)
    sa = s.new_empty((group * m, k // 16))
    factors = f.new_empty(2)
    cfg = pingpong_config(fp4=True, tile_k=256 if k % 256 == 0 and not k128 else 128)
    with torch.cuda.device(a.device):
        for start in range(0, experts, group):
            count = min(group, experts - start)
            prep = prepare(
                "partner_z" if weights is None else "weighted_z",
                count * m,
                k // 16,
                cols,
                segment=k,
                reverse=reverse,
                vpl=vpl,
                pack_scales=pack
                and tmp.data_ptr() % 8 == 0
                and coins.data_ptr() % 16 == 0,
            )
            gemm = compile_nvfp4_grouped_gemm(
                NVFP4Problem(m, n, k), cfg, experts=count, outer_factor_mode="pair"
            )
            rows = slice(start * m, (start + count) * m)
            slots = slice(start * k, (start + count) * k)
            launch(
                prep,
                count * k,
                n,
                q[slots],
                s[slots],
                f,
                signs,
                b,
                sb,
                tmp[rows],
                maximum,
                coins[rows],
                sa,
                factors,
                *(() if weights is None else (weights[slots],)),
            )
            gemm(
                _packed_fp4_view(a[rows]),
                _packed_fp4_view(b[: count * n]),
                sa[: count * m].view(count * m // 128, k // 128, 1024),
                sb[: count * n].view(count * n // 128, k // 128, 1024),
                out[rows],
                factors,
            )
    return out


@group_dw.register_fake
def _fake(
    a,
    tmp,
    q,
    s,
    f,
    signs,
    maximum,
    coins,
    weights,
    experts,
    cols,
    vpl,
    pack,
    k128,
    group,
):
    return a.new_empty((a.shape[0], q.shape[1] * 2), dtype=torch.bfloat16)


def operands(row):
    # Record the two real dW calls once, outside any measurement.
    data, ids, inv, dy = sample(*row["shape"])
    run = build("eden", ids, inv, SiTUExpertSchedule(**row["plan"]), "hidden")
    join, product = eden._join, eden._product
    pending = {}
    pairs = {}

    def record_join(*args, **kwargs):
        result = join(*args, **kwargs)
        if args[7] == "partner_z":
            pending[id(result[0])] = args
        return result

    def record_product(*args, **kwargs):
        result = product(*args, **kwargs)
        if args[6] == "plain" and id(args[1]) in pending:
            q, s, f, signs, tmp, mx, coins, _, cols, vpl, pack, e, *weights = (
                pending.pop(id(args[1]))
            )
            inputs = (
                args[0],
                tmp,
                q,
                s,
                f,
                signs,
                mx,
                coins,
                weights[0] if weights else None,
                e,
                cols,
                vpl,
                pack,
                args[8],
            )
            pairs["down" if weights else "gate_up"] = (inputs, result[0])
        return result

    with (
        patch.object(eden, "_join", record_join),
        patch.object(eden, "_product", record_product),
    ):
        torch.autograd.grad(run(*data), data, dy)
    assert set(pairs) == {"down", "gate_up"}
    return pairs


def _short_pair(a, b):
    """Isolated screen with no four-second gaps. Use full pairs for decisions."""
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    groups = []
    for i, order in enumerate(("AB" * 5, *ORDERS)):
        group = {"A": [], "B": [], "order": order}
        for arm in order:
            graph = a if arm == "A" else b
            start.record()
            for _ in range(10):
                graph.replay()
            end.record()
            end.synchronize()
            group[arm].append(start.elapsed_time(end) / 10)
        if i:
            groups.append(group)
    speedup = 1 / median(median(g["B"]) / median(g["A"]) for g in groups)
    medians = {arm: median(t for g in groups for t in g[arm]) for arm in ("A", "B")}
    return {
        "groups": groups,
        "summary": {"median_ms": medians, "speedup_a_over_b": speedup},
    }


def screen(row, wave=False, counters=False):
    if counters:
        eviction = torch.empty(256 * 2**20, device="cuda", dtype=torch.uint8)

    e = row["shape"][0]
    records = {}
    for side, (args, ref) in operands(row).items():
        records[side] = {}
        if counters:
            choices = [42] if side == "down" else [35, -e]
        elif wave:
            choices = [-e]
            if e == 60:
                choices += [28, 42, 14] if side == "down" else [28, 35, 21, 14]
            elif e == 36 and side == "gate_up":
                choices += [14, 28]
        else:
            choices = [g for g in range(e // 2, 3, -1) if e % g == 0 and e // g <= 10]
        for g in [e, *choices]:

            def run(g=g, args=args):
                return group_dw(*args, g)

            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                y = run()
            graph.replay()
            assert torch.equal(y, ref) and y.isfinite().all(), (side, g)
            if counters:
                eviction.zero_()
                torch.cuda.synchronize()
                print(row["shape"], side, g, flush=True)
                torch.cuda.cudart().cudaProfilerStart()
                graph.replay()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                records[side][g] = {"shape": row["shape"]}
                continue
            if g == e:
                control = graph, y
                continue
            result = _short_pair(control[0], graph)
            records[side][g] = result
            v = result["summary"]
            print(
                row["shape"],
                side,
                g,
                *[round(ms * 1000, 2) for ms in v["median_ms"].values()],
                round(v["speedup_a_over_b"], 4),
                flush=True,
            )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", type=int, nargs="+")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--wave", action="store_true")
    modes.add_argument(
        "--counters",
        action="store_true",
        help="Profile complete dW graphs for cases 2 and 3",
    )

    options = parser.parse_args()
    rows = json.loads(PLANS.read_text())["rows"]
    rows.append({**rows[3], "shape": [60, 4096, 4, 768, 256]})
    if options.counters and set(options.cases) - {2, 3}:
        parser.error("Counters require shapes 2 or 3")
    results = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in options.cases:
            results[i] = screen(rows[i], options.wave, options.counters)
            options.output.write_text(json.dumps(results, allow_nan=False) + "\n")
