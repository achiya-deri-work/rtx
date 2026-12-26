"""Disambiguate E128 dX and dW with the same GEMM shape at capture."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx.kernels import nvfp4_gemm

from .compare_situ_adam_pack import TrainingSeeds, build, grid, pub
from .situ_backward_order import InputFirst


def check():
    shape, base, _ = grid.registered(3)
    plan = replace(
        base, gate="fma", joint_scatter=True, wide_down=True, adjoint="paired_stream"
    )
    work = pub.inputs(shape)
    ref = pub.oracle(*work)
    original = nvfp4_gemm.compile_nvfp4_grouped_gemm
    traces = {}

    def logged(problem, *args, **kwargs):
        if torch.cuda.is_current_stream_capturing() and not kwargs.get("wide_panel"):
            traces[key].append(
                [problem.m, problem.n, problem.k, kwargs.get("outer_factor_mode")]
            )
        return original(problem, *args, **kwargs)

    for key in ("dynamic", "dynamic_first", "staged", "staged_first"):
        mode, _, first = key.partition("_")
        rewrite = (InputFirst if first else TrainingSeeds)(
            ("routed",), share_gradient=False
        )
        traces[key] = []
        with (
            config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
            patch.object(nvfp4_gemm, "compile_nvfp4_grouped_gemm", logged),
        ):
            build(mode, {"nv": plan}, work, ref)
        print(key, traces[key], flush=True)
    return traces


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = check()
    with args.out.open("x") as f:
        json.dump(data, f)
