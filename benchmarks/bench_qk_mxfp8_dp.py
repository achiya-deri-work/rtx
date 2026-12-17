"""Compare packed dP, the QK-only hybrid and public BF16 on a full training step."""
import argparse
from contextlib import nullcontext
import json
import statistics
from unittest.mock import patch

import torch

import rtx
import rtx._qk_mxfp8_attention as mx_attention
from bench_rtx_fa4 import CASES, Case, input_data


WORKLOADS = {
    "uniform_mha128": Case(True, (1024,) * 32, (1024,) * 32, 8, 8, 128, True),
    "ragged_gqa64": CASES["b16_2k_causal_gqa64"],
}
ARMS = ("mx_dp", "qk_only", "bf16")
OUTPUTS = ("out", "dq_source", "dk_source", "dv", "affine_grad", "gain_grad")


def errors(actual, reference):
    result = {}
    for name in actual:
        x, y = actual[name].float(), reference[name].float()
        if not (x.isfinite().all() and y.isfinite().all()):
            raise RuntimeError(f"Nonfinite {name}")
        result[name] = ((x - y).norm() / y.norm().clamp_min(1e-12)).item()
    return result


def measure(case, *, inline_v=False):
    torch.manual_seed(1472)
    (q, k, v), dout, options = input_data(case, 1472)
    angle = torch.randn(len(q), case.d // 2, device=q.device)
    sin, cos = angle.sin(), angle.cos()
    layers = {arm: rtx.RMSNormRoPEScale(case.hq, case.d, initial_scale=1., device=q.device,
              output_format="dense" if arm == "bf16" else "mxfp8", tuning_policy=False) for arm in ARMS}
    raw_backward = mx_attention._packed_backward_op

    def step(arm, grad):
        # The experimental numerical recipe is private to this capture.
        calls = 0

        def native_dp(*args):
            nonlocal calls
            calls += 1
            return raw_backward(*args, mx_dp=True, inline_v=inline_v)

        guard = patch.object(mx_attention, "_packed_backward_op", native_dp) if arm == "mx_dp" else nullcontext()
        with guard:
            layer = layers[arm]
            qm, km = layer(q, k, sin, cos)
            out = rtx.flash_attention(qm, km, v, **options)
            grads = torch.autograd.grad(out, (q, k, v, *layer.parameters()), grad)
            if arm == "mx_dp" and calls != 1:
                raise RuntimeError("Workload did not enter the native dP kernel")
        return dict(zip(OUTPUTS, (out.detach(), *grads), strict=True))

    graphs, outputs = {}, {}
    stream = torch.cuda.current_stream()
    for arm in ARMS:
        step(arm, dout)
        graphs[arm] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[arm], stream=stream):
            outputs[arm] = step(arm, dout)
        graphs[arm].replay()
    samples = {a: [] for a in ARMS}
    for shift in range(len(ARMS)):
        order = ARMS[shift:] + ARMS[:shift]
        for arm in (*order, *reversed(order)):
            graph = graphs[arm]
            graph.replay()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(12):
                graph.replay()
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end) * 1000 / 12)
    torch.testing.assert_close(outputs["mx_dp"]["out"], outputs["qk_only"]["out"], rtol=0., atol=0.)
    result = {
        "samples_us": samples,
        "median_us": {arm: statistics.median(s) for arm, s in samples.items()},
        "paired_speedup": {arm: statistics.median(b / x for b, x in zip(samples[arm], samples["mx_dp"]))
                           for arm in ("qk_only", "bf16")},
        "relative_l2": {arm: errors(outputs["mx_dp"], outputs[arm]) for arm in ("qk_only", "bf16")},
        "extra_packed_bytes": ((0 if inline_v else v.numel()) + dout.numel()) // 32 * 33,
    }
    del graphs, outputs
    # AdamW updates are measured outside the timed graph on matched gradients/seeds.
    optimizers = {arm: torch.optim.AdamW(layer.parameters(), lr=1e-3, weight_decay=0.)
                  for arm, layer in layers.items()}
    initial = {name: p.detach().clone() for name, p in layers["bf16"].named_parameters()}
    for step_id in range(3):
        grad = torch.randn_like(dout) if step_id else dout
        for arm in ARMS:
            grads = step(arm, grad)
            layers[arm].rmsnorm_weight.grad = grads["affine_grad"]
            layers[arm].scales.grad = grads["gain_grad"]
            optimizers[arm].step()
    updates = {arm: {name: p.detach() - initial[name] for name, p in layer.named_parameters()}
               for arm, layer in layers.items()}
    result["adamw_3step_update_relative_l2"] = {arm: errors(updates["mx_dp"], updates[arm])
                                               for arm in ("qk_only", "bf16")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=WORKLOADS)
    parser.add_argument("--inline-v", action="store_true", help="Pack each V tile in its owning CTA.")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        row = measure(WORKLOADS[args.case], inline_v=args.inline_v)
    print(json.dumps({"case": args.case, "inline_v": args.inline_v, "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
                      "result": row}, indent=2))
