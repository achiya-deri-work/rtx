"""Compare the compiled shared SiTU expert after optimizer publication.

Use the same capped SiTU as train_packed_1b on both arms. The small routed
bank is used only to bind the module. No routing, residuals or optimizer
work is in either CUDA graph.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

import rtx
from rtx.optim._experts import mx_config
from rtx.optim._layers import Gated

from .compare_fused_situ_eden import measure
from .compare_situ_backward import capture, metrics


def arm(mx, x, dy, cache, policy, effort, shared_input="global"):
    torch.manual_seed(2506)
    model = rtx.BalancedMoE(
        1024, 8, 256, top_k=4, shared_hidden_features=256,
        backend="mxfp8" if mx else "nvfp4_situ_eden",
        config=mx_config() if mx else None,
        autotune="off", device="cuda", dtype=torch.bfloat16,
        **({} if mx else dict(
            situ_rotation_size=16, situ_route_gradient="hidden", situ_shared_rotation_size=128,
        )),
    )
    opt = rtx.optim.Muon(
        model, weight_storage="mxfp8" if mx else "nvfp4", autotune=effort,
        autotune_cache_dir=cache / ("mx" if mx else policy),
    )
    layer = model.shared_gate_up[0]._rtx_shared
    if mx:
        # Match the training harness. The default shared MXFP8 GLU is SiLU.
        layer = Gated(layer.gate, layer.down, "situ", SimpleNamespace(beta=4.0, linear_beta=25.0))
        del layer.gate.consumer_edges
        layer.gate.data = layer.gate.pack(opt._slots[layer.gate.edge].master.bfloat16())
        edges = layer.gate.edge, layer.down.edge
    else:
        opt.enable_delayed_experts_(saved_input="token", shared_dw=policy, shared_input=shared_input)
        edges = layer.pair.edges
    with torch.random.fork_rng(devices=[x.device]):
        torch.autograd.grad(layer(x), (x, *edges), dy)
    graphs = capture(lambda a, b, c: layer(a), (x, *edges), dy)
    forward, backward, y, grads = graphs
    forward.replay()
    backward.replay()
    for v in (y, *grads):
        if not v.isfinite().all():
            raise ValueError("Nonfinite shared expert result")
    plans = [opt.tuning_results[opt._slots[p].name] for p in edges if opt._slots[p].name in opt.tuning_results]
    # Keep all input, parameter and optimizer storage alive during replay.
    return graphs, (model, opt, layer), tuple(opt._slots[p].master for p in edges), plans


def check_reference(x, dy, weights, pair, arms):
    """Compare the same activations and all three derivatives after timing."""
    from rtx.experimental_situ_moe import SHARED_SCHEDULE

    inputs = tuple(t.detach().float().requires_grad_() for t in (x, *weights))
    a, gu, down = inputs
    gate, up = (a @ gu.T).chunk(2, dim=-1)
    hidden = torch.tanh(gate / 4) * gate.sigmoid() * (100 * torch.tanh(up / 25))
    reference = hidden @ down.T
    grads = torch.autograd.grad(reference, inputs, dy.float())
    ref = reference.detach()

    def compare(y, actual):
        y = y.detach().float()
        return {
            "y": {
                "rel_l2": ((y - ref).norm() / ref.norm()).item(),
                "cos": torch.nn.functional.cosine_similarity(y.flatten(), ref.flatten(), dim=0).item(),
            },
            **metrics(actual, grads),
        }

    result = {}
    for name, (f, b, y, actual) in arms.items():
        f.replay()
        b.replay()
        result[name] = compare(y, actual)
    control = pair._dense(x, SHARED_SCHEDULE, None)
    result["nv_global"] = compare(control, torch.autograd.grad(control, (x, *pair.edges), dy))
    return result


def run(options):
    torch.manual_seed(411)
    x = torch.randn(options.tokens, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    cache = options.output.parent / "shared-situ-cache"
    mx, owner_mx, wm, tm = arm(True, x, dy, cache, options.shared_dw, options.effort)
    nv, owner_nv, wn, tn = arm(False, x, dy, cache, options.shared_dw, options.effort, options.shared_input)
    if not all(torch.equal(a, b) for a, b in zip(wm, wn, strict=True)):
        raise ValueError("Master weights differ")
    record = measure({"mx": mx, "nv": nv}, ("mx", "nv"), 16)
    record.update(
        tokens=options.tokens, shared_dw=options.shared_dw, shared_input=options.shared_input, effort=options.effort,
        torch=str(torch.__version__), device=torch.cuda.get_device_name(),
        tuning={"mx": tm, "nv": tn},
    )
    for col, phase in enumerate(("forward", "backward", "combined"), 1):
        record[phase + "_ratios"] = [
            median(t[col] for t in group if t[0] == "mx") / median(t[col] for t in group if t[0] == "nv")
            for group in record["groups"]
        ]
    print(record["backward_ratios"])
    if options.check_reference:
        record["vs_fp32"] = check_reference(
            x, dy, wn, owner_nv[2].pair, {"mx": mx, "nv": nv}
        )
    options.output.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=51200)
    parser.add_argument("--shared-dw", choices=("forward", "backward"), default="forward")
    parser.add_argument("--shared-input", choices=("global", "row"), default="global")
    parser.add_argument("--check-reference", action="store_true")
    parser.add_argument("--effort", choices=("quick", "balanced", "thorough"), default="balanced")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())
