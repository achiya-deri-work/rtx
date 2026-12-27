"""Compare no-grad dynamic RTX linears with calibrated inference snapshots."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

import rtx

from .profile_transformer_stack import paired
from .readme_bench import CASES, inputs

LINEARS = tuple(name for name, shape in CASES.items() if shape[0] == "linear")


def capture(model, x):
    run = torch.compile(model, fullgraph=True, dynamic=False)
    for _ in range(4):
        run(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        y = run(x)
    graph.replay()
    return graph, y


def run(case, fmt, root, tokens):
    torch._dynamo.reset()
    model, x, _ = inputs(case, fmt, root / "cache")
    model.eval()
    x = x.detach()
    if tokens is not None:
        if not 0 < tokens <= x.shape[0]:
            raise ValueError("Choose a positive prefix of the benchmark input")
        x = x[:tokens]
    with rtx.inference(policy=rtx.AutotunePolicy.preset("thorough")) as session:
        prepared = session.prepare_linear(model, x)
        print(case, fmt, len(x), prepared.choice, flush=True)
        a, ya = capture(model, x)
        b, yb = capture(prepared, x)
        if not torch.equal(ya, yb):
            raise AssertionError("Calibration outputs differ")
        x.normal_()
        a.replay()
        b.replay()
        if not torch.equal(ya, yb):
            raise AssertionError("Fresh input replay differs")

        def replay(g):
            for _ in range(12):
                g.replay()

        result = paired(
            lambda: replay(a),
            lambda: replay(b),
            metadata={
                "case": case,
                "fmt": fmt,
                "tokens": len(x),
                "device_name": torch.cuda.get_device_name(),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
            },
        )
        result["selected"] = asdict(prepared.choice)
        print("Paired dynamic / selected", result["summary"]["speedup_a_over_b"], flush=True)
        (root / f"linear_{case}_{len(x)}_{fmt}.json").write_text(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=LINEARS, default=LINEARS)
    parser.add_argument("--formats", nargs="+", choices=["nvfp4", "mxfp8"], default=["nvfp4", "mxfp8"])
    parser.add_argument("--tokens", type=int, nargs="+", default=[None])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for case in args.cases:
            for tokens in args.tokens:
                for fmt in args.formats:
                    run(case, fmt, args.out, tokens)


if __name__ == "__main__":
    main()
