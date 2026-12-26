"""E32 whole updates with exact rebatching of Muon, embedding and shared dW."""

import argparse
import json
from contextlib import nullcontext
from copy import copy
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config
from torch.utils.cpp_extension import load

from rtx import _routing_hard as hard
from rtx.experimental_situ_inductor import E32SiTUBackward

from . import compare_masked_updates as run
from . import snapshot_masked_e32 as archive

KEYS = ("mx", "nv", "mx_fast", "nv_fast")
SCREEN = archive.CONTROL.parent / "jointdw1.json"


def compare(board, grouped, tokens=8192, split=False, *, rounding=False, repair=False):
    rounding = rounding or repair
    if rounding and (tokens != 8192 or split):
        raise ValueError(
            "Use the original 8K shared reduction for the rounding comparison"
        )
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    a, ids, ref, meta = archive.inputs(board, run.SEED)
    assert not grouped or a.opt == "muon"
    held = ids[a.steps :]
    screen = json.loads(SCREEN.read_text())
    assert screen["tokens"] == a.seq * a.batch and screen["torch"] == ref["torch"]
    assert screen["plans"]["old"] == a.tuning["sharednv"]
    chosen = screen["plans"]["nv"]
    changed = {
        k
        for k in set(chosen) | set(a.tuning["sharednv"])
        if chosen.get(k) != a.tuning["sharednv"].get(k)
    }
    assert changed <= {"down_dw_tile", "gu_dw_tile", "joint_tile", "dw_k128"}
    scaled = tokens != 8192
    data = {}
    if scaled:
        a.batch = tokens // a.seq
        a.scale_pool = True
        # The direct reduction is qualified only through 8K.
        a.preparation = dict(a.preparation, peak_warps=0)
        a.steps = 12 + 16 * run.REPEATS
        ids, task = archive.batches(run.large.audit.TOKENS, a)
        held = ids[a.steps :]
        data = {
            "task": task,
            "preparation": a.preparation,
            "data": archive.digest([ids[: a.steps]]),
            "validation": archive.digest([held]),
        }
    if split:
        from rtx.autotune.situ_eden import _search_space

        plan, _, _ = _search_space(
            tokens,
            512,
            512,
            512,
            torch.cuda.get_device_properties(0).multi_processor_count,
            True,
            rotation_size=16,
            allow_split_k=True,
        )
        split_plan = dict(
            chosen, down_dw_tile=plan.down_dw_tile, gu_dw_tile=plan.gu_dw_tile
        )
        assert "_split" in plan.down_dw_tile
        data["split_plan"] = split_plan
        path = archive.CONTROL.parent / "stack"
        if scaled:
            path = path / str(tokens)
        previous = json.loads((path / f"fast{board}.json").read_bytes())
        assert previous["ref"] == meta
        if scaled:
            assert all(data[k] == previous[k] for k in ("data", "validation", "task"))
        data["state_match"] = []
    counts = {}
    if rounding:
        data["dense_counts"] = {}

    def key(name):
        return "mx" if name.startswith("mx") else "publish"

    def create(name):
        torch.compiler.reset()
        cfg = copy(a)
        fast = rounding or name.endswith("_fast") or name == "nv_split"
        cfg.ordered_embedding = fast
        cfg.group_dense_muon = fast and grouped
        nv = key(name) == "publish"
        if nv and fast:
            cfg.tuning = dict(
                a.tuning, sharednv=split_plan if name == "nv_split" else chosen
            )
        rewrite = E32SiTUBackward() if nv else None
        compiler_pass = rewrite
        if name in ("nv_evict", "nv_inline", "nv_repair"):
            cfg.tuning["sharednv"] = dict(chosen, adjoint_path="paired_evict")
        if name in ("nv_inline", "nv_repair"):
            from rtx.experimental_dense_inductor import DenseScaleRounding

            dense = DenseScaleRounding()

            def compiler_pass(graph):
                rewrite(graph)
                dense(graph)

        # The graph is built once per live router owner. Scope the experimental
        # schedule to cold construction, with independent owners for each arm.
        plan = partial(hard.HardRoutingPlan, narrow_repair=name.endswith("_repair"))
        scope = (
            patch.object(hard, "HardRoutingPlan", wraps=plan)
            if repair
            else nullcontext()
        )
        with (
            scope as factory,
            config.patch(post_grad_custom_pre_pass=compiler_pass, fx_graph_cache=False),
        ):
            arm = archive.experiment.DecoderArm(cfg, key(name), ids)
        if repair:
            assert factory.call_count >= a.depth
            for c in factory.call_args_list:
                assert c.args[0].shape == (tokens, 32) and c.args[1] == 4
                assert c.args[6] == "native_warp_fused" and c.kwargs["stages"] is None
        if name in ("nv_inline", "nv_repair"):
            data["dense_counts"] = dict(dense.counts)
            print("dense rewrites", data["dense_counts"], flush=True)
            assert (
                dense.counts["projections"] == 2 * a.depth
                and dense.counts["situ"] == a.depth
            )
        assert arm.init == ref["init"]
        assert (arm.opt.dense_plan is not None) == cfg.group_dense_muon
        if nv:
            counts[name] = dict(rewrite.counts)
            assert counts[name] == dict(
                ref["counts"]["publish"], bytes=1152 * a.depth * tokens
            )
        for layer in arm.model.layers:
            att = layer.self_attn
            assert not att.causal and att.qk_norm.eps == 1e-6
            assert layer.mlp.sinkhorn_length == a.seq and layer.mlp.publish == nv
            for linear in (att.qkv_proj, att.out_proj):
                assert isinstance(
                    linear, archive.job.Direct if nv else archive.job.Projection
                )
        return arm

    def validate(arms):
        scores = {}
        for name, arm in arms.items():
            if split and name != "nv_split":
                assert arm.history == previous["history"][name][: arm.cursor]
            elif not scaled and not split:
                assert arm.history == ref["history"][key(name)][: arm.cursor], (
                    name,
                    arm.cursor,
                )
            scores[name] = arm.check(held)
        if rounding:
            pairs = (
                [("mx_fast", "mx_repair"), ("nv_inline", "nv_repair")]
                if repair
                else [("nv_fast", "nv_evict"), ("nv_fast", "nv_inline")]
            )
            for baseline, tag in pairs:
                base = arms[baseline]
                assert scores[tag] == scores[baseline]
                assert torch.equal(arms[tag].rng, base.rng)
                archive.job.equal(arms[tag].opt.state(), base.opt.state())
            assert torch.isfinite(torch.tensor(list(scores.values()))).all()
            return scores
        if split:
            x, y = arms["nv_fast"], arms["nv_split"]
            assert torch.equal(x.rng, y.rng)
            data["state_match"].append(
                all(
                    torch.equal(a, b)
                    for a, b in zip(x.opt.state(), y.opt.state(), strict=True)
                )
            )
        if scaled or split:
            assert torch.isfinite(torch.tensor(list(scores.values()))).all()
            return scores
        for name in ("mx", "nv"):
            x, y = arms[name], arms[name + "_fast"]
            assert scores[name] == scores[name + "_fast"]
            assert torch.equal(x.rng, y.rng)
            archive.job.equal(x.opt.state(), y.opt.state())
        return scores

    keys = (*KEYS[2:], "nv_split") if split else KEYS[2:] if scaled else KEYS
    if rounding:
        keys = (*KEYS[2:], "nv_evict", "nv_inline")
    if repair:
        keys = ("mx_fast", "nv_inline", "mx_repair", "nv_repair")
    result = run.interleave(keys, bool(board), create, validate)
    return {
        **result,
        "ref": meta,
        "tokens": tokens,
        **data,
        "counts": counts,
        "grouped": grouped,
        "chosen": chosen,
        "steps": 12 + 16 * run.REPEATS,
        "screen": run.large.control.signature(SCREEN),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=int, choices=(0, 1))
    parser.add_argument("out", type=Path)
    parser.add_argument("--grouped", action="store_true")
    parser.add_argument(
        "--tokens", type=int, choices=(8192, 16384, 32768), default=8192
    )
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--rounding", action="store_true")
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    archive.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run.large.control.write(
            args.out,
            compare(
                args.board,
                args.grouped,
                args.tokens,
                args.split,
                rounding=args.rounding,
                repair=args.repair,
            ),
        )
