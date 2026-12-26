"""Fullgraph comparison. Replace just the join and grouped GEMM in backward."""

import argparse
import json
import operator
from pathlib import Path
from statistics import median

import torch
from torch._inductor import config

from .bench_situ_dw_groups import PLANS, SiTUExpertSchedule, build, sample
from .compare_situ_experts import capture, measure, memory


class GroupPass:
    def __init__(self, down, gate):
        self.groups = {"down": down, "gate_up": gate}
        self.applied = set()

    def __call__(self, graph):
        ops = torch.ops.rtx_experimental
        for node in list(graph.nodes):
            if node.target != ops.situ_product.default or node.args[6] != "plain":
                continue
            a, b, sa, sb, factors, aux, _, _, k128, experts = node.args
            join = b.args[0]
            if join.target != ops.situ_join.default:
                continue
            assert [v.args for v in (b, sb, sa, factors)] == [
                (join, i) for i in range(4)
            ]
            q, s, f, signs, tmp, maximum, coins, mode, cols, vpl, pack, e, *rest = (
                join.args
            )
            assert mode == "partner_z" and e == experts and not aux
            weight = rest[0] if rest else None
            side = "down" if weight is not None else "gate_up"
            group = self.groups[side]
            if not group:
                continue
            (out,) = node.users
            assert out.target == operator.getitem and out.args[1] == 0
            with graph.inserting_before(node):
                new = graph.call_function(
                    torch.ops.rtx_study.situ_group_dw.default,
                    (
                        a,
                        tmp,
                        q,
                        s,
                        f,
                        signs,
                        maximum,
                        coins,
                        weight,
                        e,
                        cols,
                        vpl,
                        pack,
                        k128,
                        group,
                    ),
                )
            new.meta.update(out.meta)
            out.replace_all_uses_with(new)
            for old in (out, node, b, sb, sa, factors, join):
                graph.erase_node(old)
            self.applied.add(side)


def compare(row, down, gate, *, native=False, swap=False):
    """A negative group size reverses packing. Native uses the schedule directly."""
    shape = row["shape"]
    data, ids, inv, dy = sample(*shape)
    graphs = {}
    mem = {}
    order = ("grouped", "original") if swap else ("original", "grouped")
    for label in order:
        torch.compiler.reset()
        rewrite = GroupPass(down, gate) if label == "grouped" and not native else None
        fn = build(
            "eden",
            ids,
            inv,
            SiTUExpertSchedule(**row["plan"], reverse_x=native and label == "grouped"),
            "hidden",
        )
        with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
            f, b, y, g = capture(fn, data, dy)
            if rewrite:
                assert rewrite.applied == {
                    key for key, value in rewrite.groups.items() if value
                }, rewrite.applied
            compiled = torch.compile(
                fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
            mem[label] = memory(compiled, data, dy)
            graphs[label] = (f, b, y, g)
    for seed in (982, 1033):
        if seed == 1033:
            torch.manual_seed(seed)
            with torch.no_grad():
                data[0].normal_()
                dy.normal_()
        for f, b, y, g in graphs.values():
            torch.manual_seed(seed)
            f.replay()
            b.replay()
        a, b = graphs.values()
        for u, v in zip([a[2], *a[3]], [b[2], *b[3]], strict=True):
            assert torch.equal(u, v) and u.isfinite().all()
    print(shape, down, gate, "fullgraph exact", mem, flush=True)
    timings = measure(graphs, tuple(graphs.keys()), replays=5)
    ratios = []
    for group in timings["groups"]:
        ratios.append(
            [
                median(t[j] for t in group if t[0] == "grouped")
                / median(t[j] for t in group if t[0] == "original")
                for j in (1, 2, 3)
            ]
        )
    speedup = [1 / median(r) for r in zip(*ratios, strict=True)]
    print(shape, down, gate, speedup, flush=True)
    return {
        "shape": shape,
        "plan": row["plan"],
        "down": down,
        "gate_up": gate,
        "native": native,
        "memory_bytes": mem,
        "speedup": speedup,
        **timings,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "cases", nargs="+", help="shape index,down group size,gate/up group size"
    )
    p.add_argument(
        "--native", action="store_true", help="Use the installed reverse_x schedule"
    )
    p.add_argument("--swap", action="store_true", help="Run the candidate first")
    args = p.parse_args()
    rows = json.loads(PLANS.read_text())["rows"]
    rows.append({**rows[3], "shape": [60, 4096, 4, 768, 256]})
    results = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for spec in args.cases:
            i, d, g = map(int, spec.split(","))
            if args.native and (d or g != -rows[i]["shape"][0]):
                p.error("Native requires down=0 and gate/up=-experts")
            results.append(compare(rows[i], d, g, native=args.native, swap=args.swap))
            args.output.write_text(json.dumps(results, allow_nan=False) + "\n")
