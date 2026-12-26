"""Replay the paired E128 study with library QB pricing in both formats."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from . import live_situ_mx_output as live
from .situ_muon_symmetric import install

pair = live.pair


def run(opt, path):
    original = pair.job.build
    built = []

    def build(args, arm):
        model = original(args, arm)
        for layer in model.layers:
            router = layer.mlp.router
            assert (
                router.config.qb_backend == "native_warp_wide"
                and router.autotune == "off"
            )
            router.config = replace(
                router.config, qb_backend="native_warp_fused", qb_threads=256
            )
            router._refresh_selection_spec()
        built.append(arm)
        return model

    write = pair.control.write

    def save(out, data):
        assert sorted(built) == ["mx", "publish"]
        data.update(
            qb_backend="native_warp_fused",
            qb_threads=256,
            library={
                str(p): pair.signature(p)
                for p in (
                    Path(__file__).relative_to(Path.cwd()),
                    Path("rtx/_routing_hard.py"),
                    Path("rtx/kernels/routing_selection.py"),
                    Path("rtx/routing.py"),
                )
            },
        )
        write(out, data)

    with (
        install(True),
        patch.object(pair.job, "build", build),
        patch.object(pair.control, "write", save),
    ):
        live.run(opt, path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    pair.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(a.opt, a.out)
