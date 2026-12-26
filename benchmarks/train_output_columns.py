"""Replay the frozen D512 intervention with a single NVFP4 orientation."""

import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor
from torch._inductor import config

from . import output_dw_pack as op
from . import train_output_window as src

ind = op.ind
MODE = "dx_first"


@torch.library.custom_op(
    "rtx_study::draw_columns", mutates_args=(), device_types="cuda"
)
def draw(
    y: Tensor, x: Tensor, w: Tensor, u: Tensor, key: str, mode: str
) -> tuple[Tensor, Tensor]:
    # Fallback with exactly the same uniform tail and arithmetic as the control.
    from rtx.fp8_bwd import _launch_dx

    _, _, qw, aw, _, fw, xt, xa, _, _ = op.direct._direct_axes(y, u[256:], [x, w])
    dw = op.direct._gemm(qw, xt, aw, xa, fw, "64x64")
    return _launch_dx(y, x, w, key), dw


@draw.register_fake
def fake(y, x, w, u, key, mode):
    return torch.empty_like(x), torch.empty_like(w)


class Rules(ind.DenseScaleRounding):
    def __init__(self):
        super().__init__(projection_zero_safe=True)
        self.hits = 0

    def uuid(self):
        return ind.get_hash_for_files(
            (__file__, op.__file__), extra=str(super().uuid())
        )

    def __call__(self, graph):
        super().__call__(graph)
        for node in list(graph.nodes):
            if node.target != draw._opoverload:
                continue
            y, x, w, rand, key, mode = node.args
            assert rand.target == ind.prims.random
            seeds, index, length = ind._seed(rand)
            assert ind._single(rand) is node and length == 256 + 8192 * 512 // 8
            ind._replace(node, op.columns, (y, x, w, seeds, index, key, mode))
            lookup = rand.args[1]
            graph.erase_node(rand)
            graph.erase_node(lookup)
            self.hits += 1
            self.counts["projections"] += 1
            self.counts["bytes"] += length * 4
        graph.lint()


class Output(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, key):
        ctx.save_for_backward(x, w)
        ctx.key = key
        return op.direct._direct_forward(x, w, "projection_wide")

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        y = grad.contiguous()
        u = torch.rand(y.numel() // 8 + 256, device=y.device, dtype=torch.float32)
        dx, dw = draw(y, x, w, u, ctx.key, MODE)
        return dx, dw, None


def capture(a, ids, ref):
    torch.compiler.reset()
    rules = Rules()
    with (
        patch.object(src, "Output", Output),
        config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False),
    ):
        arm = src.train.DecoderArm(a, "publish", ids, model_factory=src.build)
    assert arm.init == ref["init"] and arm.replay.graph is not None
    assert rules.hits == 6 and dict(rules.counts) == ref["counts"]["s16"]["round"], (
        rules.hits,
        rules.counts,
    )
    return arm


def run(opt, seed):
    original = src.make

    def make(a, ids, k, ref):
        return capture(a, ids, ref) if k == "long" else original(a, ids, k, ref)

    with patch.object(src, "make", make):
        data = src.run(opt, seed)
    archived = (src.ROOT / "follow" / f"{opt}{seed}.json").read_bytes()
    ref = json.loads(archived)
    for key in ("history", "checks", "final", "study", "device", "torch", "source"):
        assert json.loads(json.dumps(data[key])) == ref[key], key
    data["control"] = sha256(archived).hexdigest()
    data["mode"] = MODE
    data["source"].update(
        {
            Path(f).name: sha256(Path(f).read_bytes()).hexdigest()
            for f in (__file__, op.__file__)
        }
    )
    return data


if __name__ == "__main__":
    src.screen.main(run)
