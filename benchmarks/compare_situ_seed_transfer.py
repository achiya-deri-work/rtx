"""Check the scale RNG pass against archived training runs and audit step gaps."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from torch._inductor import config

from . import compare_situ_h128_scale as scale
from . import compare_situ_published_model as job
from .situ_hidden_panels import count_panels
from .situ_partner_rng import TrainingSeeds
from .train_situ_neighbors import REFERENCE, signature, write

REFERENCES = {
    "e64": scale.ROOT / "half/final64.json",
    "e128": REFERENCE.with_name("guard0.json"),
    "e128_32": REFERENCE,
}
ROLES = ("qkv", "o", "shared", "routed")


def compare(case, path, mx):
    reference = REFERENCES[case]
    ref = scale.load(reference)
    device = torch.cuda.get_device_properties(0)
    assert str(device.uuid) == ref["device"] and str(torch.__version__) == ref["torch"]
    a = argparse.Namespace(
        tokens=ref["tokens"], depth=ref["depth"], tall=ref.get("tall", False)
    )
    scale.configure(a, {"share_input": None} | ref)
    a.reverse = ref["reverse"]
    a.eval_no_grad = ref.get("eval_no_grad", False)
    a.bank_plan = ref["nv"]
    a.half_panel = ref.get("half_panel", False)
    a.group_dense_muon = ref.get("group_dense_muon", False)
    a.bf16_router = ref.get("router_projection") == "bf16_fp32"
    a.qk_tiles = ref.get("qk_tiles", 1)
    a.rotary_panels = ref.get("rotary_panels")
    a.inline_phases = True
    a.audit_boundaries = mx
    a.control = "mx" if mx else "materialized"
    ids = job.make_ids(a, scale.CORPUS, False)
    counts = {}

    def build(args, key, batches):
        torch._dynamo.reset()
        active = key == "publish"
        rewrite = TrainingSeeds(
            ROLES if active else (), share_gradient=bool(ref.get("share_dy"))
        )
        with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
            arm = job.Arm(args, "mx" if key == "mx" else "publish", batches)
        counts[key] = dict(rewrite.counts)
        print(key, counts[key], flush=True)
        for name, value in ref.get("share_dy", {}).items():
            expected = value if ("situ_" in name) == (key != "mx") else 0
            assert rewrite.counts[name] == expected, counts
        assert all(rewrite.counts[r] == a.depth * active for r in ROLES), counts
        return arm

    assert config.post_grad_custom_pre_pass is None
    with ExitStack() as stack:
        if ref.get("wide_repair"):
            stack.enter_context(scale.wide_repair_plans())
        if panels := ref.get("hidden_panels"):
            hits = stack.enter_context(count_panels(panels["routed"], panels["shared"]))
        pair = job.compare(a, ids, arm_factory=build)
        if panels:
            assert hits["routed"] == hits["shared"] >= a.depth
    for field in (
        "data",
        "validation",
        "init",
        "params",
        "seed",
        "depth",
        "orders",
        "steps",
        "tokens",
    ):
        assert pair[field] == ref[field], field
    for key, history in pair["history"].items():
        role = "mx" if key == "mx" else "publish"
        assert history == ref["history"][role], key
        for test, old in zip(pair["checks"], ref["checks"], strict=True):
            assert test["validation"][key] == old["validation"][role], key
    pair.update(
        counts=counts,
        case=case,
        reference=signature(reference),
        repeats=a.repeats,
        gap_s=4,
    )
    write(path, pair)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=REFERENCES)
    p.add_argument("out", type=Path)
    p.add_argument("--mx", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh output")
    job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        compare(args.case, args.out, args.mx)
