"""Compile the whole decoder and loss with a fixed, previously timed layer schedule."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch._inductor import config
from torch._inductor.custom_graph_pass import CustomGraphPass

from . import report_tail_fast as report
from .tail_fast_rope import core

perf = report.perf


class BackwardDraws(CustomGraphPass):
    """Keep the decoder's three stochastic packs per block in the backward."""

    def __init__(self, layout, tokens):
        # The SiTU joint pack includes four sign vectors. The two
        # projections each reserve space for two sign vectors.
        m = tokens * layout.width
        gate = 2 * tokens * layout.hidden
        self.expected = (
            (512 + 2 * (m // 16 + gate // 16),),
            (256 + m // 8,),
            (256 + 3 * m // 8,),
        ) * layout.depth

    def uuid(self):
        return sha256(Path(__file__).read_bytes()).hexdigest(), self.expected

    def __call__(self, graph):
        draws = [n for n in graph.nodes if n.target == torch.ops.aten.rand.default]
        if not draws:
            return
        print(
            "DRAWS",
            len(draws),
            {n.meta.get("partitioner_tag") for n in draws},
            flush=True,
        )
        if tuple(tuple(n.args[0]) for n in draws) != self.expected:
            raise ValueError("Unrecognized NVFP4 rounding sequence")
        for n in draws:
            n.meta["partitioner_tag"] = "must_be_in_backward"


class WholeModel(perf.Runner):
    def compiler_check(self, args):
        def compile_decoder(model, opts, *, fused):
            if not fused:
                raise ValueError("Expected D64 decoder")
            model.layers = torch.nn.ModuleList(
                perf.layers.CommonBlock(l, perf.layers.normalized, core)
                for l in model.layers
            )
            self.metrics = torch.compile(
                perf.job.metrics, fullgraph=True, dynamic=False, options=opts
            )
            # Compile forward and backward before auditing RNG consumption.
            # CUDA library initialization and compiler example runs are setup.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                model.zero_grad(set_to_none=True)
                self.metrics(model, self.buf)[0].backward()

        with patch.object(perf.layers, "compile_common", compile_decoder):
            super().compiler_check(args)


def run(reference, dest):
    if dest.exists():
        raise FileExistsError(dest)
    ref = report.read(reference)
    cfg = argparse.Namespace(**ref["setup"])
    cfg.layout = perf.layers.Layout(**cfg.layout)
    if ref["board"] != perf.job.board():
        raise ValueError("Changed board")
    apply = perf.layers.apply

    def reuse(model, mode, tokens, tune):
        def plans(mode, role, width):
            plan = ref["models"][mode]["plans"][role]
            spec = plan["specs"][plan["index"]]
            return (tuple(spec) if isinstance(spec, list) else spec,)

        with patch.object(perf.layers, "plans", plans):
            return apply(model, mode, tokens, False)

    with (
        TemporaryDirectory() as tmp,
        patch.object(perf, "Runner", WholeModel),
        patch.object(perf.layers, "apply", reuse),
        config.patch(
            fallback_random=True,
            emulate_precision_casts=True,
            joint_custom_pre_pass=BackwardDraws(cfg.layout, cfg.batch * 512),
        ),
    ):
        cfg.tune = False
        # Resetting the compiler before the second arm keeps both measured
        # graphs alive but invalidates the first arm's recapture for phases.
        cfg.profile = False
        cfg.dest = Path(tmp) / "full.json"
        perf.run(cfg)
        result = json.loads(cfg.dest.read_text())
    if result["tokens"] != ref["tokens"] or any(
        result["models"][k][field] != ref["models"][k][field]
        for k in ("mx", "nv")
        for field in ("init", "rng")
    ):
        raise ValueError("Different training stream")
    result["setup"].update(dest=str(dest), compile="decoder_and_loss")
    result.update(
        control=sha256(reference.read_bytes()).hexdigest(),
        driver=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(result, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(args.reference, args.dest)
