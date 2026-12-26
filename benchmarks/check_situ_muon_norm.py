"""Replay the divergent 3,000-step Muon seed with per-layer norm reductions."""

import argparse
from pathlib import Path

import torch
from torch._inductor import config

from .train_situ_panels import (
    EARLIER,
    REFERENCE,
    STUDY,
    ShareGradient,
    Training,
    load,
    scale,
    settings,
    signature,
    stream,
    write,
)


def verify(path):
    current = load(STUDY / "muon/publish713.json")
    prior = load(EARLIER / "muon/bf16_fp32_713.json")
    ref = load(REFERENCE)
    assert (
        str(torch.cuda.get_device_properties(0).uuid)
        == current["device"]
        == prior["device"]
    )
    a = argparse.Namespace(
        tokens=32768, tall=False, depth=4, study=STUDY, panel_reference=ref
    )
    scale.configure(a, ref)
    a.seed, a.steps = 713, 4500
    a.qk_tiles = ref["qk_tiles"]
    a.group_dense_muon = a.bf16_router = True
    a.bank_plan = ref["nv"]
    a.inline_phases = False
    ids = stream(a, a.seed)
    trainer = Training(a, "publish", ids, None)
    assert trainer.live.opt.dense_plan is not None
    result = trainer.run()
    for key in ("validation", "init", "data", "zero", "tokens"):
        assert prior[key] == result[key] == current[key]
    result["reference"] = signature(REFERENCE)
    result["independent_norms"] = True
    result["first_difference"] = next(
        (
            i
            for i, (x, y) in enumerate(
                zip(result["history"], prior["history"][:3000], strict=True), 1
            )
            if x != y
        ),
        None,
    )
    result["identical_readouts"] = all(
        x[k] == y[k]
        for x, y in zip(result["fixed"], prior["fixed"], strict=True)
        for k in ("native", "bf16")
    )
    print(result["first_difference"], result["identical_readouts"], flush=True)
    write(path, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    settings()
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        config.patch(post_grad_custom_pre_pass=ShareGradient(), fx_graph_cache=False),
        scale.wide_repair_plans(),
    ):
        verify(args.out)
