"""Stage timings for MXFP8 projection backward. Run after bench_output_backward."""
import argparse
import json
from pathlib import Path
import statistics

import torch
import triton

from benchmarks.bench_output_backward import PACKS, _rows, pack, positions, prepare, products, runners, tune
from benchmarks.profile_transformer_stack import sample
from rtx.kernels.qk_mxfp8_output import restore_output
from rtx.kernels.qk_mxfp8_projection import dgrad_zero_dq


def profile(folder, d, name):
    lengths = PACKS[name]
    t, w, b = sum(lengths), 8*d, len(lengths)
    path = tune(folder, t, w, w)
    _, _, cu, bound = positions(lengths, d)
    dy = torch.randn(t, w, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(w, w, device="cuda", dtype=torch.bfloat16)
    o = (torch.randn(t, 8, d, device="cuda") * 32).to(torch.float8_e4m3fn)
    os = o.new_full((t, 8, d//32), 122, dtype=torch.uint8)
    raw = o.view(torch.uint8)
    restored = restore_output(raw, os)
    dx, dw, cfg = runners(path, t, w, w, b, dy.device, torch.cuda.current_stream().cuda_stream)
    rows = cu.new_empty(dw.quantized_b.shape[1])
    do = torch.empty_like(dy)
    grad = torch.empty_like(weight)
    def mapping():
        _rows[(rows.numel() // 32,)](cu, rows, t, b, triton.next_power_of_2(b))
    def restored_step():
        activation = restore_output(raw, os)
        grad_weight = dy.T @ activation.flatten(1)
        return dgrad_zero_dq(dy, weight, activation, cu, bound, True), grad_weight

    def rescaled_step():
        wide, grad_weight = products(dy, weight, raw, os, cu, "rescale", path)
        return prepare(wide, raw, os, cu, bound), grad_weight

    def fused_step(variant):
        return products(dy, weight, raw, os, cu, "fused", path, variant)

    expected, expected_dw = rescaled_step()
    for variant in (0, 1):
        actual, actual_dw = fused_step(variant)
        for a, ref in zip((*actual, actual_dw), (*expected, expected_dw), strict=True):
            if not torch.equal(a.view(torch.uint8), ref.view(torch.uint8)):
                raise ValueError(f"fused projection mismatch in {name}, tile {variant}")

    calls = {
        "restore": lambda: restore_output(raw, os),
        "bf16_dw": lambda: dy.T @ restored.flatten(1),
        "bf16_do_with_prep": lambda: dgrad_zero_dq(dy, weight, restored, cu, bound, True),
        "mx_do_with_operand_quant": lambda: dx(dy, weight, do),
        "mx_prep": lambda: prepare(do, raw, os, cu, bound),
        "row_map": mapping,
        "dy_pack": lambda: pack(dy, None, rows, dw.quantized_a, dw.scales_a, cfg.quant_a.scale_layout, False),
        "rescale_pack": lambda: pack(o, os, rows, dw.quantized_b, dw.scales_b,
                                     cfg.resolved_quant_b().scale_layout, False),
        "square_pack": lambda: pack(o, os, rows, dw.quantized_b, dw.scales_b,
                                    cfg.resolved_quant_b().scale_layout, True),
        "mx_dw": lambda: dw.matmul(grad),
        "restore_total": restored_step,
        "rescale_total": rescaled_step,
        "fused_total": lambda: fused_step(0),
        "fused_separate_o": lambda: fused_step(1),
    }
    times = {}
    for label, fn in calls.items():
        for _ in range(3):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(10):
                fn()
        times[label] = [100 * v for v in sample(graph.replay)]
    buffers = [t for op in (dx,dw) for t in (op.quantized_a, op.quantized_b, op.scales_a,
                                              op.scales_b, op.workspace) if t is not None]
    print(name, {k: round(statistics.median(v), 2) for k,v in times.items()})
    dw_buffers = (dw.quantized_a, dw.quantized_b, dw.scales_a, dw.scales_b, dw.workspace)
    return dict(component_us=times, buffer_bytes=sum(t.nbytes for t in buffers),
                fused_runner_bytes=sum(t.nbytes for t in dw_buffers if t is not None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    root = parser.parse_args().output
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(438)
        data = {name: profile(root, d, name) for name,d in (("images",64), ("text",128))}
        (root / "components.json").write_text(json.dumps(data, allow_nan=False))
