"""Matched trials with the corrected dense Muon norms and QKV panel schedules."""

import argparse
import gc
from pathlib import Path

import torch
from torch._inductor import config

from . import train_situ_panels as study
from .report_situ_h128_learning import match
from .situ_share_dy import ShareGradient
from .train_situ_h128_learning import (
    LIMIT,
    SEEDS,
    STEPS,
    Training,
    digest,
    frozen,
    settings,
    write,
)
from .train_situ_h128_pool import stream
from .train_situ_router_projection import signature

ROOT = study.STUDY.parent / "rotary/neighbors"
REFERENCE = ROOT.parent / "guard1.json"


class NeighborGraph(ShareGradient):
    """Count actual graph calls to both packers, before changing any dY inputs."""

    def __call__(self, graph):
        for node in graph.nodes:
            if node.op != "call_function":
                continue
            key = str(node.target)
            if key == "rtx_experimental.study_rotary_panels.default" and (
                node.kwargs.get("neighbors", False)
                or (len(node.args) == 9 and node.args[-1] is True)
            ):
                self.counts["qkv_neighbors"] += 1
            elif key == "rtx_experimental.situ_neighbor_pack.default":
                self.counts["o_neighbors"] += 1
        super().__call__(graph)


def trial(a, ids, key, baseline, rewrite):
    gc.collect()
    torch.cuda.empty_cache()
    arm = "mx" if key == "mx" else "publish"
    a.neighbor_scales = key == "neighbors"
    trainer = Training(a, arm, ids, baseline)
    assert (trainer.live.opt.dense_plan is not None) == (a.opt == "muon")
    for layer, checker in zip(
        trainer.live.model.layers, trainer.common.layers, strict=True
    ):
        bank = layer.mlp
        assert (
            bank.publish == (arm == "publish")
            and bank.router.affinity_precision == "bf16_fp32"
        )
        assert (
            checker.mlp.mode == "bf16"
            and checker.mlp.router.affinity_precision == "fp32"
        )
        assert not hasattr(checker.self_attn, "rotary_panel")
        att = layer.self_attn
        if arm == "mx":
            assert att.rotary_panel == tuple(a.rotary_panels["mx"])
        else:
            assert (
                bank.plan.adjoint == bank.shared_schedule.adjoint_path == "paired_panel"
            )
            assert tuple(att.qkv_proj.plan[0][:2]) == tuple(a.rotary_panels["nv"])
            assert getattr(att.out_proj, "neighbor_scales", False) == a.neighbor_scales
            assert (len(att.qkv_proj.plan[0]) == 3) == a.neighbor_scales
    for k in study._READERS:
        if ("situ_" in k) == (arm == "publish"):
            assert rewrite.counts[k] >= a.depth
    record = trainer.run()
    record.update(recipe=key, reference=signature(REFERENCE), independent_norms=True)
    if a.neighbor_scales:
        record["compiled_neighbors"] = {
            role: rewrite.counts[role + "_neighbors"] for role in ("qkv", "o")
        }
        assert all(n >= a.depth for n in record["compiled_neighbors"].values()), (
            rewrite.counts
        )
    return record


def configuration(opt, ref):
    a = argparse.Namespace(tokens=32768, tall=False, depth=4, study=ROOT)
    study.scale.configure(a, ref)
    a.steps, a.opt = LIMIT, opt
    a.group_dense_muon = opt == "muon"
    if opt == "adamw":
        a.schedules = None
    a.bank_plan = ref["nv"]
    a.bf16_router = True
    a.inline_phases = False
    a.qk_tiles = ref["qk_tiles"]
    a.rotary_panels = ref["rotary_panels"]
    return a


def cohort(opt, folder, candidate):
    folder.mkdir(parents=True, exist_ok=True)
    ref = study.load(REFERENCE)
    a = configuration(opt, ref)
    if candidate:
        from . import situ_neighbors  # noqa: F401

    rewrite = NeighborGraph()
    assert config.post_grad_custom_pre_pass is None
    controls = []
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        study.scale.wide_repair_plans(),
    ):
        for key in ("mx", "nv", "neighbors") if candidate else ("mx", "nv"):
            a.panel_reference = ref
            for idx, seed in enumerate(SEEDS):
                a.seed = seed
                prior = study.load(study.STUDY / opt / f"mx{seed}.json")
                assert str(torch.cuda.get_device_properties(0).uuid) == prior["device"]
                assert str(torch.__version__) == prior["torch"] == ref["torch"]
                ids = stream(a, seed)
                baseline = None if key == "mx" else controls[idx]
                dest = folder / f"{key}{seed}.json"
                print("start", opt, key, seed, flush=True)
                if dest.exists():
                    result = study.load(dest)
                else:
                    if candidate and key != "neighbors":
                        raise ValueError("Complete the frozen control cohort first")
                    result = trial(a, ids, key, baseline, rewrite)
                assert (result["recipe"], result["seed"], result["opt"]) == (
                    key,
                    seed,
                    opt,
                )
                assert result["reference"] == signature(REFERENCE)
                assert result["protocol"] == signature(ROOT / "protocol.md")
                for k in (
                    "init",
                    "params",
                    "data",
                    "validation",
                    "device",
                    "tokens",
                    "zero",
                ):
                    assert result[k] == prior[k], k
                assert result["data"] == digest([ids[:STEPS]])
                assert result["consumed"] == digest([ids[: result["step"]]])
                if baseline is None:
                    controls.append(result)
                else:
                    match(baseline, result)
                if not dest.exists():
                    write(dest, result)
                print("saved", dest, flush=True)
                del ids
            if key == "mx":
                dest = folder / "margins.json"
                margins = frozen(controls)
                if dest.exists():
                    assert study.load(dest) == margins
                else:
                    write(dest, margins)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("cohort", choices=("controls", "candidate"))
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        cohort(args.opt, args.out / args.opt, args.cohort == "candidate")
