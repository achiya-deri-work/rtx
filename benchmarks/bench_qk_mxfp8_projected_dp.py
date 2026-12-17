"""Inclusive projection + prologue + causal attention training comparison on SM120."""
import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

import rtx
from rtx._qk_mxfp8_projected import _ProjectedAttention, packed_projected_attention, projected_attention
from bench_qk_mxfp8_dp import WORKLOADS as DP_WORKLOADS, errors
from bench_rtx_fa4 import Case, backend_api, input_data


WORKLOADS = {
    **DP_WORKLOADS,
    "uniform_4k_mha128": Case(True, (4096,) * 8, (4096,) * 8, 8, 8, 128, True),
    "uniform_8k_mha128": Case(True, (8192,) * 4, (8192,) * 4, 8, 8, 128, True),
}


ARMS = ("bf16", "qk_only", "staged", "inline_v", "producer_do", "both", "producer_control", "qk_producer_control")


META_PRODUCTS = {
    "mx_pv": (True, False, False),
    "mx_dv": (False, True, False),
    "mx_ds": (False, False, True),
    "mx_pv_dv": (True, True, False),
    "mx_all": (True, True, True),
    "mx_square_dp": (False, False, False),
    "mx_square_pv_dv": (True, True, False),
    "mx_square_all": (True, True, True),
    "mx_square_delta": (True, True, True),
    "mx_square_compact_kv": (True, True, True),
    "mx_square_combined": (True, True, True),
    "mx_square_decoded": (True, True, True),
    "mx_square_decoded_compact": (True, True, True),
    "mx_square_matched": (True, True, True),
    "mx_square_directional": (True, True, True),
    "mx_square_half": (True, True, True),
}


def measure(case, arms=ARMS, references=None, *, paired=None, profile=None):
    references = {} if references is None else references
    torch.manual_seed(1472)
    (q, k, v), grad, opts = input_data(case, 1472)
    dy = grad.flatten(1)
    width = case.hq * case.d
    weight = (torch.randn(width, width, device=q.device) / math.sqrt(width)).bfloat16().requires_grad_()
    phase = torch.randn(len(q), case.d // 2, device=q.device)
    sin, cos = phase.sin(), phase.cos()
    prologues = {
        arm: rtx.RMSNormRoPEScale(case.hq, case.d, initial_scale=1., device=q.device,
                                  output_format="dense" if arm == "bf16" or arm in references else "mxfp8", tuning_policy=False)
        for arm in arms
    }

    def step(arm):
        layer = prologues[arm]
        arm, _, schedule = arm.partition("@")
        square_qk = arm.startswith("mx_square_")
        if arm in ("mx_square_decoded", "mx_square_decoded_compact") and schedule in ("7", "8"):
            y = packed_projected_attention(
                layer, q, k, v, weight, sin, cos, opts["cu_seqlens_q"], opts["max_seqlen_q"],
                causal=case.causal, schedule=int(schedule),
            )
            return gradients_for(y, layer)
        if square_qk:
            from rtx._qk_mxfp8_square import square_prologue
            qm, km = square_prologue(layer, q, k, sin, cos, opts["cu_seqlens_q"], opts["max_seqlen_q"], schedule=int(schedule or 0))
        else:
            qm, km = layer(q, k, sin, cos)
        if arm in references:
            if arm == "fa2":
                from torch.nn.attention import SDPBackend, sdpa_kernel
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    attended = references[arm](qm, km, v, **opts)
            else:
                attended = references[arm](qm, km, v, **opts)
            y = F.linear(attended.flatten(1), weight)
        elif arm in ("bf16", "qk_only"):
            y = F.linear(rtx.flash_attention(qm, km, v, **opts).flatten(1), weight)
        else:
            inputs = (qm, km, v, weight, opts["cu_seqlens_q"], opts["cu_seqlens_k"],
                      opts["max_seqlen_q"], opts["max_seqlen_k"])
            if arm in META_PRODUCTS:
                pv, dv, ds = META_PRODUCTS[arm]
                correction = {"mx_square_half": "decoded", "mx_square_decoded": "decoded", "mx_square_decoded_compact": "decoded",
                              "mx_square_directional": "decoded", "mx_square_matched": "matched"}.get(arm, "saved")
                y = projected_attention(
                    *inputs, causal=case.causal, mx_pv=pv, mx_dv=dv, mx_ds=ds, qk_square=square_qk and ds,
                    fused_delta=correction != "saved" or arm in ("mx_square_delta", "mx_square_combined"),
                    compact_kv=arm in ("mx_square_compact_kv", "mx_square_combined", "mx_square_decoded_compact"),
                    correction=correction, directional_ds=arm == "mx_square_directional", schedule=int(schedule or 0), half_dq=arm == "mx_square_half",
                )
            elif arm == "both":
                y = projected_attention(*inputs)
            else:
                producer = {"producer_do": "packed", "producer_control": "control",
                            "qk_producer_control": "control"}.get(arm, "torch")
                y = _ProjectedAttention.apply(*inputs, arm != "qk_producer_control",
                                              arm in ("inline_v", "producer_control"), producer, False, False, False, False)
        return gradients_for(y, layer)

    def gradients_for(y, layer):
        gradients = torch.autograd.grad(y, (q, k, v, weight, *layer.parameters()), dy)
        return dict(zip(("out", "dq", "dk", "dv", "dw", "affine", "gain"), (y.detach(), *gradients), strict=True))

    if profile is not None:
        # Keep inputs and layer parameters alive across all captured replays.
        return profile(step)

    graphs, outputs = {}, {}
    stream = torch.cuda.current_stream()
    for arm in arms:
        step(arm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs[arm] = step(arm)
        graphs[arm] = graph
        graph.replay()

    if paired is not None:
        return paired(graphs, outputs)

    numerical = {}
    for arm in arms:
        if arm in META_PRODUCTS or arm in ("bf16", "qk_only", "staged", "qk_producer_control") or "staged" not in arms:
            continue
        for key in ("out", "dw"):
            torch.testing.assert_close(outputs[arm][key], outputs["staged"][key], atol=0., rtol=0.)
        numerical[arm] = errors(outputs[arm], outputs["staged"])
        if max(numerical[arm].values()) > .015:
            raise RuntimeError(f"{arm} vs staged MX dP exceeds 1.5% relative L2: {numerical[arm]}")
    if {"producer_control", "both"} <= set(arms):
        # Same GEMM and rounding in the two arms. dQ uses FP32 atomics across CTAs.
        control = errors(outputs["both"], outputs["producer_control"])
        numerical["both_vs_producer_control"] = control
        if max(control.values()) > .001:
            raise RuntimeError(f"producer-packing mismatch: {control}")

    if "mx_square_all" in outputs:
        for name in ("mx_square_delta", "mx_square_compact_kv", "mx_square_combined"):
            if name in outputs:
                numerical[name] = errors(outputs[name], outputs["mx_square_all"])
                if max(numerical[name].values()) > .001:
                    raise RuntimeError(f"{name} differs from the six-product reference: {numerical[name]}")
    recipe_errors = {
        arm: {ref: errors(outputs[arm], outputs[ref]) for ref in ("bf16", "both") if ref in arms}
        for arm in arms if arm in META_PRODUCTS
    }
    samples = {arm: [] for arm in arms}
    for shift in (0, len(arms) // 3, 2 * len(arms) // 3):
        order = arms[shift:] + arms[:shift]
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
    return {
        "reference_relative_l2_vs_rtx_bf16": {arm: errors(outputs[arm], outputs["bf16"]) for arm in references},
        "samples_us": samples, "median_us": {k: statistics.median(v) for k, v in samples.items()},
        "relative_l2_vs_staged": numerical, "recipe_relative_l2": recipe_errors,
        "paired_speedup_vs_qk_only": {
            arm: statistics.median(b / x for b, x in zip(samples["qk_only"], t, strict=True))
            for arm, t in samples.items() if "qk_only" in samples
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=WORKLOADS)
    parser.add_argument("--confirm", action="store_true", help="Time only deployment baselines and the combined path.")
    parser.add_argument("--meta", nargs="+", choices=list(META_PRODUCTS),
                        help="Compare the selected MX products with the previous path and both BF16/QK controls.")
    parser.add_argument("--fa4-source", type=Path, help="Compare the selected products with native Torch FA2 and pinned upstream FA4.")
    args = parser.parse_args()
    arms = ("bf16", "qk_only", "staged", "both", "qk_producer_control") if args.confirm else ARMS
    if args.meta:
        arms = ("bf16", "qk_only", "qk_producer_control", "both", *dict.fromkeys(args.meta))
    references, sources = {}, {}
    if args.fa4_source:
        arms = ("bf16", "fa2", "fa4", "qk_producer_control", *(args.meta or ["mx_square_all"]))
        for name in ("fa2", "fa4"):
            references[name], sources[name] = backend_api(name, args)
    with torch.cuda.stream(torch.cuda.Stream()):
        results = measure(WORKLOADS[args.case], arms, references)
    print(json.dumps({"case": args.case, "torch": str(torch.__version__),
                      "device": torch.cuda.get_device_name(), "references": sources, "results": results}, indent=2))
