"""Hold the exact 1024 bound fixed and change only packed backward UNIFORM_LEN."""
from contextlib import nullcontext
import json
import os
from unittest.mock import patch

import torch
import rtx
from rtx import _qk_mxfp8_attention as mx
from rtx.autotune.self_attention import _revision
from rtx.autotune.mxfp8_attention import compare


def probe(hk):
    torch.manual_seed(419)
    model = rtx.MXFP8SelfAttention(512, num_kv_heads=hk, causal=hk == 2, device="cuda")
    x = torch.randn(16384, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    angle = torch.randn(len(x), 32, device="cuda")
    cu = torch.arange(17, device="cuda", dtype=torch.int32) * 1024
    sin, cos, dy = angle.sin(), angle.cos(), torch.randn_like(x)
    leaves = (x, *model.parameters())
    original = mx.wrap_triton
    index = mx.packed_backward.arg_names.index("UNIFORM_LEN")
    calls = []

    class Ragged:
        def __getitem__(self, grid):
            launch = original(mx.packed_backward)[grid]

            def run(*args, **kwargs):
                assert args[index] == 1024 and kwargs["MAX_K"] == 1024
                calls.append(1)
                return launch(*args[:index], 0, *args[index+1:], **kwargs)
            return run

    def redirect(kernel):
        return Ragged() if kernel is mx.packed_backward else original(kernel)

    def step():
        y = model(x, sin=sin, cos=cos, cu_seqlens=cu, max_seqlen=1024)
        return y.detach(), *torch.autograd.grad(y, leaves, dy)

    def capture(ragged):
        # Only intercept eager kernel launch during construction of the B graph.
        with (patch.object(mx, "wrap_triton", redirect) if ragged else nullcontext()):
            step()
            step()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                outputs = step()
        graph.replay()
        return graph, outputs

    a, expected = capture(False)
    b, actual = capture(True)
    assert len(calls) == 3
    errors = [((u.float() - v.float()).norm() / u.float().norm()).item()
              for u, v in zip(expected, actual, strict=True)]
    assert all(0 <= e < .005 for e in errors)
    timing = compare(a, b, repeats=4, gap=4.)
    return dict(kv_heads=hk, causal=hk == 2, source=_revision(), torch=str(torch.__version__),
                device=torch.cuda.get_device_name(), ordinal=os.getenv("CUDA_VISIBLE_DEVICES"),
                relative_l2=errors, spaced=timing)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        for hk in (8, 2):
            print(json.dumps(probe(hk), allow_nan=False), flush=True)
