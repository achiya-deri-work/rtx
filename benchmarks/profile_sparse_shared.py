"""Counterfactual cost of one H256 shared expert on the sparse block fixture."""

import argparse
import json
from pathlib import Path

import torch

from benchmarks.profile_sparse_moe import compiled
from benchmarks.profile_sparse_stack import samples
from rtx.moe import BalancedMoE


def capture(args):
    x, gu, down, _, _, _, dy = torch.load(
        args.fixture, map_location="cuda", weights_only=True
    )
    quick = args.variant in ("quick", "saved_quick", "outer_quick")
    opts = {}
    if args.variant == "saved_quick":
        opts = {"shared_backward_state": "mxfp8"}
    if args.variant == "outer_quick":
        opts = {
            "shared_backward_state": "mxfp8",
            "shared_measurement_mode": "outer_capture",
        }
    if args.variant == "graph_quick":
        from rtx import AutotunePolicy
        from rtx.autotune.mlp import tune_mxfp8_mlp

        if args.cache is None:
            raise ValueError("Pass --cache for the outer graph tuning study")
        tuned = tune_mxfp8_mlp(
            x,
            gu[0],
            down[0],
            backward_state="mxfp8",
            tuning_policy=AutotunePolicy.preset("quick"),
            measurement_mode="outer_capture",
            output_dir=args.cache,
        )
        print("graph winner", tuned.config.gate_backward.quant_schedule, flush=True)
        opts = {"shared_backward_state": "mxfp8", "shared_config": tuned.config}
    if args.variant == "saved":
        from rtx.mlp import MXFP8MLPConfig

        opts = {
            "shared_backward_state": "mxfp8",
            "shared_config": MXFP8MLPConfig(
                gate_backend="prequant",
                down_backend="prequant",
                recompute_backend="prequant",
            ),
        }
    if args.variant in ("separate", "paired", "both"):
        from rtx._saved_mlp import down_pack_eligible, gate_transposes_eligible
        from rtx.autotune.pingpong import saved_vector_pack
        from rtx.mlp import MXFP8MLPConfig

        if args.winner is None:
            raise ValueError("Pass the saved graph winner JSON with --winner")
        cfg = MXFP8MLPConfig.from_dict(json.loads(args.winner.read_text())["config"])
        if not gate_transposes_eligible(cfg, x.size(0), x.size(1), down.size(-1)):
            raise ValueError(
                "The winner must use the fused derivative and native gate operands"
            )
        mode = {"separate": "none", "paired": "gate", "both": "both"}[args.variant]
        cfg = saved_vector_pack(cfg, mode)
        if mode == "both" and not down_pack_eligible(cfg, x.size(0), *down[0].shape):
            raise ValueError("The winner cannot use joint down preparation")
        opts = {"shared_backward_state": "mxfp8", "shared_config": cfg}
    if args.variant == "vector":
        from rtx.autotune.pingpong import narrow_saved_mlp

        cfg = narrow_saved_mlp(x.numel() // 768, 768, 256, 768)
        if cfg is None:
            raise ValueError("The vector schedule requires the aligned sparse fixture")
        opts = {"shared_backward_state": "mxfp8", "shared_config": cfg}
    autotune = "quick" if quick else "off"
    if quick and args.trials is not None:
        from rtx import AutotunePolicy

        autotune = "balanced"
        # Give both modes time to compile the full number of requested trials.
        opts["tuning_policy"] = AutotunePolicy.preset(
            "quick", max_seconds=120.0, max_trials=args.trials
        )
    model = BalancedMoE(
        768,
        60,
        256,
        top_k=4,
        shared_hidden_features=256,
        backend="bf16" if args.variant == "bf16" else "nvfp4",
        autotune=autotune,
        autotune_cache_dir=getattr(args, "cache", None),
        device="cuda",
        **opts,
    )
    gate = model.shared_gate_up[0]
    proj = model.shared_down[0]
    with torch.no_grad():
        gate.weight.copy_(gu[0])
        proj.weight.copy_(down[0])
    assert torch.equal(gate.weight, gu[0])
    base = torch.zeros_like(x, dtype=torch.float32, requires_grad=True)
    x.requires_grad_()
    params = (x, base, *gate.parameters(), *proj.parameters())
    dy = dy.bfloat16()

    def call(x, base):
        return model._with_shared(x, base, x.shape)

    if quick:
        torch.autograd.grad(call(x, base), params, dy)
    fn = compiled(call)

    for _ in range(4):
        y = fn(x, base)
        ref = torch.autograd.grad(y, params, dy)
    f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    stream = torch.cuda.current_stream()
    with torch.cuda.graph(f, stream=stream):
        z = fn(x, base)
    f.replay()
    with torch.cuda.graph(b, stream=stream):
        grads = torch.autograd.grad(z, params, dy)
    f.replay()
    b.replay()
    torch.testing.assert_close(z, y, rtol=0, atol=0)
    torch.testing.assert_close(grads, ref, rtol=0, atol=0)
    assert all(t.isfinite().all() for t in grads)
    for _ in range(200):
        f.replay()
        b.replay()
    result = {
        "variant": args.variant,
        "device": torch.cuda.get_device_name(),
        "backward": model.shared_backward_state,
        "config": str(model.shared_config),
        "forward_backward_total_ms": samples([f.replay, b.replay], 200),
    }
    # Keep graph inputs, outputs and parameter storage alive across both arms.
    return result, f, b, (model, params, dy, z, grads)


def run(args):
    pairs = {
        "pair": ("bf16", "quick"),
        "pack_pair": ("separate", "both"),
        "transpose_pair": ("separate", "paired"),
        "vector_pair": ("quick", "vector"),
        "bf16_pair": ("bf16", "vector"),
        "saved_pair": ("saved_quick", "vector"),
        "graph_pair": ("graph_quick", "vector"),
        "runtime_pair": ("saved_quick", "outer_quick"),
    }
    if args.variant in pairs:
        from benchmarks.profile_sparse_moe import measure

        a, b = [
            capture(
                argparse.Namespace(
                    fixture=args.fixture,
                    winner=getattr(args, "winner", None),
                    variant=mode,
                    cache=args.cache,
                    trials=args.trials,
                )
            )
            for mode in pairs[args.variant]
        ]

        def fb(graphs):
            graphs[1].replay()
            graphs[2].replay()

        records = {}
        left, right = pairs[args.variant]
        labels = {"bf16": "BF16", "quick": "MXFP8 quick", "vector": "MXFP8 vector"}
        labels["separate"] = "Separate gate transposes"
        labels["both"] = "Paired gate transposes and joint down preparation"
        labels["paired"] = "Paired gate transposes"
        labels["saved_quick"] = "MXFP8 quick with saved activations"
        labels["graph_quick"] = "MXFP8 outer capture with saved activations"
        labels["outer_quick"] = "MXFP8 first-hit outer capture with saved activations"
        rel_l2 = [
            float(
                (x.detach().float() - y.detach().float()).norm()
                / x.detach().float().norm().clamp_min(1e-20)
            )
            for x, y in zip((a[3][3], *a[3][4]), (b[3][3], *b[3][4]), strict=True)
        ]

        phases = [
            ("forward", a[1].replay, b[1].replay),
            ("training", lambda: fb(a), lambda: fb(b)),
        ]
        if args.variant in ("transpose_pair", "pack_pair"):
            phases.insert(1, ("backward", a[2].replay, b[2].replay))
            for t, u in zip((a[3][3], *a[3][4]), (b[3][3], *b[3][4]), strict=True):
                torch.testing.assert_close(t, u, atol=0, rtol=0)
        for key, fa, fbfn in phases:
            records[key] = measure(
                fa,
                fbfn,
                metadata={
                    "A": labels[left],
                    "B": labels[right],
                    "rel_l2_output_and_grads": rel_l2,
                    "device": a[0]["device"],
                    "torch": str(torch.__version__),
                },
                repeats=128,
            )
            print(key, records[key]["summary"])
        args.output.write_text(json.dumps(records, allow_nan=False))
        return
    result, f, b, _alive = capture(args)
    args.output.write_text(json.dumps(result, allow_nan=False))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    f.replay()
    b.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=(
            "fixed",
            "separate",
            "paired",
            "transpose_pair",
            "pack_pair",
            "both",
            "saved",
            "quick",
            "bf16",
            "vector",
            "pair",
            "vector_pair",
            "bf16_pair",
            "saved_quick",
            "outer_quick",
            "saved_pair",
            "graph_pair",
            "runtime_pair",
        ),
        default="fixed",
    )
    parser.add_argument("--winner", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument(
        "--trials",
        type=int,
        help="Allow 120 seconds for this trial count per runtime search",
    )
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
