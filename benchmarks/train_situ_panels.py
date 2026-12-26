"""Three paired E128 32K training seeds per optimizer with the registered schedule."""

import argparse
import gc
from dataclasses import asdict
from pathlib import Path

import torch
from torch._inductor import config

from . import compare_situ_h128_scale as scale
from .report_situ_h128_learning import match
from .report_situ_hidden_panels import BASE, load
from .situ_dense_muon import replay_batched_norms
from .situ_share_dy import _READERS, ShareGradient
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
from .train_situ_router_projection import STUDY as EARLIER
from .train_situ_router_projection import signature

STUDY = BASE / "dense_muon/panels/learning"
REFERENCE = STUDY.parent / "update1registered.json"


def run(a, ids, arm, control, rewrite):
    gc.collect()
    torch.cuda.empty_cache()
    trainer = Training(a, arm, ids, control)
    for layer in trainer.live.model.layers:
        bank = layer.mlp
        assert bank.router.affinity_precision == "bf16_fp32"
        assert bank.capacity == 1024 and bank.publish == (arm == "publish")
        if bank.publish:
            assert asdict(bank.plan) == {"half_panel": False, **a.bank_plan}
            assert bank.shared_schedule.adjoint_path == "paired_panel"
            assert bank.share_input == "codes"
    assert (trainer.live.opt.dense_plan is not None) == (a.opt == "muon")
    for key in _READERS:
        if ("situ_" in key) == (arm == "publish"):
            assert rewrite.counts[key] >= a.depth, rewrite.counts
    return trainer.run()


def cohort(opt, folder):
    folder.mkdir(exist_ok=True, parents=True)
    ref = load(REFERENCE)
    a = argparse.Namespace(
        tokens=32768, tall=False, depth=4, study=STUDY, panel_reference=ref
    )
    scale.configure(a, ref)
    a.steps, a.opt = LIMIT, opt
    a.group_dense_muon = opt == "muon"
    if opt == "adamw":
        a.schedules = None
    a.bank_plan = ref["nv"]
    a.bf16_router = True
    a.inline_phases = False
    a.qk_tiles = ref["qk_tiles"]
    rewrite = ShareGradient()
    if config.post_grad_custom_pre_pass is not None:
        raise RuntimeError("Expected an unused post-grad pass")
    controls = []
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        scale.wide_repair_plans(),
    ):
        for arm in ("mx", "publish"):
            for i, seed in enumerate(SEEDS):
                a.seed = seed
                prior = load(EARLIER / opt / f"bf16_fp32_{seed}.json")
                assert str(torch.cuda.get_device_properties(0).uuid) == prior["device"]
                assert str(torch.__version__) == prior["torch"] == ref["torch"]
                ids = stream(a, seed)
                dest = folder / f"{arm}{seed}.json"
                control = controls[i] if arm == "publish" else None
                print("start", opt, arm, seed, flush=True)
                if dest.exists():
                    record = load(dest)
                else:
                    record = run(a, ids, arm, control, rewrite)
                    record["reference"] = signature(REFERENCE)
                assert (record["opt"], record["arm"], record["seed"]) == (
                    opt,
                    arm,
                    seed,
                )
                assert record["reference"] == signature(REFERENCE)
                assert record["protocol"] == signature(STUDY / "protocol.md")
                for k in (
                    "device",
                    "torch",
                    "data",
                    "init",
                    "params",
                    "tokens",
                    "validation",
                    "zero",
                ):
                    assert record[k] == prior[k], k
                assert record["data"] == digest([ids[:STEPS]])
                assert record["consumed"] == digest([ids[: record["step"]]])
                if control:
                    match(control, record)
                    print(
                        "same_history",
                        opt,
                        seed,
                        record["history"][:STEPS] == prior["history"][:STEPS],
                        flush=True,
                    )
                else:
                    controls.append(record)
                if not dest.exists():
                    write(dest, record)
                del ids
                print("saved", dest, flush=True)
            if arm == "mx":
                margins = frozen(controls)
                dest = folder / "margins.json"
                if dest.exists():
                    assert load(dest) == margins
                else:
                    write(dest, margins)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("muon", "adamw"))
    p.add_argument("--out", type=Path, default=STUDY)
    args = p.parse_args()
    settings()
    with (
        # Frozen pre-fix controls. The independent reduction audit is separate.
        replay_batched_norms(),
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        cohort(args.optimizer, args.out / args.optimizer)
