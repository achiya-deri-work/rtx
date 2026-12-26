"""Profile the E128 32K seed-reuse replay and verify its training trajectory."""

import argparse

import torch
from torch._inductor import config

from . import compare_situ_live_loop as pair


def run(opt):
    c = pair.control
    a = c.configuration(opt, c.study.load(c.REFERENCE))
    a.seed = 711
    ids = c.stream(a, a.seed)
    orig = {k: c.study.load(p) for k, p in pair.paths(opt).items()}
    rewrite = pair.live.study.inline.TrainingSeeds(pair.live.study.inline.ROLES)
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        c.study.scale.wide_repair_plans(),
    ):
        arms = {}
        for key in ("nv", "mx"):
            ref = orig[key]
            assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
            assert ref["torch"] == str(torch.__version__) and ref["data"] == c.digest(
                [ids[:3000]]
            )
            arm = arms[key] = pair.job.Arm(a, "publish" if key == "nv" else key, ids)
            assert arm.init == orig["mx"]["init"] == orig["nv"]["initial"]
            assert arm.history == ref["history"][:12]
        assert rewrite.counts["bytes"] == pair.live.study.inline.REMOVED
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for i in range(12, 24):
            for key, arm in arms.items():
                torch.cuda.set_rng_state(arm.rng)
                arm.replay.buf.copy_(ids[i])
                with torch.cuda.nvtx.range(f"situ_E128_{key}_{opt}"):
                    arm.replay.graph.replay()
                arm.rng = torch.cuda.get_rng_state()
                arm.history.append([v.item() for v in arm.replay.metrics])
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        for key, arm in arms.items():
            assert arm.history == orig[key]["history"][:24]
            print("verified", key, len(arm.history), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    pair.control.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(p.parse_args().opt)
