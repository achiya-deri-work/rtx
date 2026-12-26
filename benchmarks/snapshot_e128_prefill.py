"""Reproduce a measured E128 training run and save its final BF16 parameters."""

import argparse
from pathlib import Path

import torch
from torch._inductor import config

from . import compare_situ_h128_scale as scale
from .compare_situ_published_model import Arm
from .report_situ_router_projection import audit
from .situ_share_dy import ShareGradient
from .train_situ_h128_learning import LIMIT, STEPS, common_model, digest, settings
from .train_situ_h128_pool import stream
from .train_situ_router_projection import ROOT, STUDY, signature


def inputs(opt):
    log = STUDY / opt / "fp32_711.json"
    ref = audit(log, opt, 711, "fp32")
    if ref["device"] != str(torch.cuda.get_device_properties(0).uuid) or ref[
        "torch"
    ] != str(torch.__version__):
        raise ValueError("Use the original training device and runtime")
    row = scale.load(ROOT / "tiles32.json")
    a = argparse.Namespace(tokens=32768, tall=False, depth=4)
    scale.configure(a, row)
    a.qk_tiles = row["qk_tiles"]
    a.steps, a.opt, a.inline_phases = LIMIT, opt, False
    if opt == "adamw":
        a.schedules = None
    ids = stream(a, 711)
    assert (
        digest([ids[:STEPS]]) == ref["data"]
        and digest([ids[LIMIT:]]) == ref["validation"]
    )
    meta = {
        k: ref[k]
        for k in (
            "device",
            "data",
            "validation",
            "init",
            "seed",
            "opt",
            "torch",
            "params",
            "step",
        )
    }
    meta["log"] = signature(log)
    return a, ids, ref, meta


def train(opt, dst):
    if dst.exists():
        raise FileExistsError(dst)
    a, ids, ref, meta = inputs(opt)
    rewrite = ShareGradient()
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        scale.wide_repair_plans(),
    ):
        arm = Arm(a, "publish", ids)
        assert arm.init == meta["init"]
        for point in ref["fixed"]:
            end = point["step"]
            arm.advance(end - arm.cursor)
            assert arm.history == ref["history"][:end], end
            if end % 500 == 0:
                print("verified", end, flush=True)
        assert (
            arm.cursor == STEPS and arm.check(ids[LIMIT:]) == ref["fixed"][-1]["native"]
        )
        assert sum(rewrite.counts.values()) >= 12
    state = {k: v.detach().cpu() for k, v in arm.model.state_dict().items()}
    meta["weights"] = digest(state.values())
    with dst.open("xb") as f:
        torch.save({"state": state, "meta": meta}, f)
    print("saved", meta["weights"], flush=True)


def restore(opt, path):
    a, ids, _, meta = inputs(opt)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    meta["weights"] = digest(saved["state"].values())
    if meta != saved["meta"]:
        raise ValueError("Changed weights, data, or training history")
    net = common_model(a)
    assert digest(net.parameters()) == meta["init"]
    net.load_state_dict(saved["state"], strict=True)
    assert digest(net.state_dict().values()) == meta["weights"]
    assert net.lm_head.weight is net.embed_tokens.weight
    return net.eval(), ids[LIMIT:], meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("muon", "adamw"))
    p.add_argument("path", type=Path)
    args = p.parse_args()
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args.optimizer, args.path)
