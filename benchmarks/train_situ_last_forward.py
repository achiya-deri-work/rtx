"""Three matched E128 seeds with a higher precision final attention forward."""

import argparse
import gc
from pathlib import Path

import torch
from torch._inductor import config

from .train_situ_projection_rng import (
    REMOVED,
    ROLES,
    TrainingSeeds,
    control,
)
from .train_situ_projection_rng import ROOT as INLINE

ROOT = INLINE / "last_forward"
OPS = {
    "rtx_experimental.study_mx_rotary_panels.default": "mx_qkv",
    "rtx_experimental.study_rotary_panels.default": "nv_qkv",
    "rtx.mxfp8_linear_prequant.default": "mx_o",
    "rtx_experimental.eden_projection_pack.default": "nv_o",
}
FORWARDS = {"mx_qkv": 1, "nv_qkv": 3, "mx_o": 1, "nv_o": 3}


class MixedGraph(TrainingSeeds):
    def __call__(self, graph):
        for node in graph.nodes:
            role = OPS.get(str(node.target))
            if role and node.op == "call_function":
                if role.endswith("_o"):
                    assert tuple(node.args[1].meta["val"].shape) == (768, 768)
                self.counts[role] += 1
        super().__call__(graph)


def run(opt, folder):
    folder.mkdir(parents=True, exist_ok=True)
    ref = control.study.load(control.REFERENCE)
    a = control.configuration(opt, ref)
    a.panel_reference = ref
    a.last_mx_forward = True
    rewrite = MixedGraph(ROLES)
    assert config.post_grad_custom_pre_pass is None
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        control.study.scale.wide_repair_plans(),
    ):
        for seed in control.SEEDS:
            a.seed = seed
            path = folder / f"last{seed}.json"
            assert not path.exists(), path
            mx = control.study.load(control.ROOT / opt / f"mx{seed}.json")
            base = control.study.load(INLINE / opt / f"inline{seed}.json")
            assert (
                mx["device"]
                == base["device"]
                == str(torch.cuda.get_device_properties(0).uuid)
            )
            assert base["torch"] == mx["torch"] == str(torch.__version__)
            ids = control.stream(a, seed)
            print("start", opt, seed, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            before = rewrite.counts.copy()
            trainer = control.Training(a, "publish", ids, mx)
            diff = rewrite.counts - before
            print("compiled", diff, flush=True)
            assert {k: diff[k] for k in FORWARDS} == FORWARDS
            assert all(diff[k] == 4 for k in ROLES) and diff["bytes"] == REMOVED
            assert trainer.live.history != base["history"][:100]
            assert (trainer.live.opt.dense_plan is not None) == (opt == "muon")
            assert [
                hasattr(l.self_attn, "last_key") for l in trainer.live.model.layers
            ] == [False] * 3 + [True]
            assert all(
                l.mlp.publish
                and l.mlp.router.affinity_precision == "bf16_fp32"
                and l.mlp.plan.adjoint
                == l.mlp.shared_schedule.adjoint_path
                == "paired_panel"
                for l in trainer.live.model.layers
            )
            assert all(
                l.mlp.mode == "bf16" and not hasattr(l.self_attn, "last_key")
                for l in trainer.common.layers
            )
            result = trainer.run()
            assert rewrite.counts - before == diff, "Unexpected recompile"
            result.update(
                recipe="last",
                reference=control.signature(control.REFERENCE),
                independent_norms=True,
                study=control.signature(ROOT / "protocol.md"),
                compiled=dict(diff),
            )
            control.match(mx, result)
            assert result["consumed"] == control.digest([ids[: result["step"]]])
            control.write(path, result)
            print("saved", path, flush=True)
            del trainer, ids


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.opt, args.out / args.opt)
