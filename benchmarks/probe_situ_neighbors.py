"""Forward QKV and output projection distortion and timing at E128 training shapes."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import sleep

import torch

from rtx import experimental_direct_projection as direct
from rtx.models.decoder import RotaryEmbedding

from .compare_situ_published_model import settings
from .situ_neighbors import OutputProjection
from .situ_rotary_panels import panels


def error(y, ref):
    x = ref.flatten()
    q = y.float().flatten()
    return [float((q - x).norm() / x.norm()), float(q.dot(x) / x.dot(x))]


def probe():
    def sample():
        x = torch.randn(32768, 768, device="cuda")
        normed = torch.nn.functional.rms_norm(x, (768,)).bfloat16()
        o = (torch.randn_like(x) * 0.1).bfloat16()
        w = (torch.randn(2304, 768, device="cuda") * 0.02).bfloat16()
        out = (torch.randn(768, 768, device="cuda") * 0.02 / 8**0.5).bfloat16()
        norm = torch.ones(2, 64, device="cuda", dtype=torch.bfloat16)
        c, s = RotaryEmbedding(64, 512, theta=1e4, device="cuda").values(512)
        return normed, w, norm, c, s, o, out

    torch.manual_seed(805)
    tensors = sample()

    def call(neighbor):
        x, w, norm, c, s, o, out = tensors
        y, qk = panels(x, w, norm, c, s, 16384, "k256_full_n", "stream", neighbor)
        fn = OutputProjection if neighbor else direct._Direct
        z = fn.apply(o, out, False, "k256_full_n", "plain", "64x128", "dw_first")
        return y, qk, z

    graphs = []
    for bit in [False, True]:
        call(bit)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            result = call(bit)
        graphs.append((g, result))
    samples = []
    for seed in [805, 806, 807]:
        torch.manual_seed(seed)
        for source, dest in zip(sample(), tensors, strict=True):
            dest.copy_(source)
        x, w, _norm, _c, _s, o, out = tensors
        raw = x.float() @ w.float().T
        ref_o = o.float() @ out.float().T
        row = {}
        for name, (g, res) in zip(("base", "adjacent"), graphs, strict=True):
            g.replay()
            y, qk, z = res
            assert torch.isfinite(qk).all()
            row[name] = {"qkv": error(y, raw), "o": error(z, ref_o)}
        samples.append(row)
        print(row, flush=True)
    times = {"base": [], "adjacent": []}
    for j, pattern in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
        if j:
            sleep(4)
        for g, _ in graphs:
            for _ in range(16):
                g.replay()
        for key in pattern:
            idx = int(key == "B")
            g = graphs[idx][0]
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(32):
                g.replay()
            b.record()
            b.synchronize()
            times[("base", "adjacent")[idx]].append(a.elapsed_time(b) * 1000 / 32)
    print("median us", *(median(x) for x in times.values()))
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "errors": samples,
        "times_us": times,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    settings()
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        record = probe()
    with args.path.open("x") as f:
        json.dump(record, f, allow_nan=False)
