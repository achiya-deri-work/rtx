"""Compare only packed_backward against the 115fc58 source on identical schedule 8 inputs."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import triton

import rtx._qk_mxfp8_attention as mx
from survey_mxfp8_training import coverage, recipe, workload

CONTROL = "9231d343624fc6764defbda67fc61aa9f8496053f058a5a0b014b67353b35786"


def previous(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CONTROL:
        raise ValueError("expected packed kernel from 115fc58")
    spec = importlib.util.spec_from_file_location("rtx.kernels._control_115fc58", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.packed_backward


def run(name, old):
    case = workload(name)
    arm = recipe(case, 8)
    live = []

    def guard():
        live.append(torch.cuda.memory_allocated())
        if torch.cuda.mem_get_info()[0] < 6 * 2**30:
            raise RuntimeError("insufficient free memory")

    def profile(step):
        graphs, values = {}, {}
        for key, kernel in (("A", old), ("B", mx.packed_backward)):
            with patch.object(mx, "packed_backward", kernel):
                step(arm)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    values[key] = step(arm)
                graphs[key] = graph
                for _ in range(5):
                    graph.replay()
        errors, absolute = coverage.differences(values["B"], values["A"])
        if max(errors.values()) > .001 or absolute["out"] or absolute["dw"]:
            raise RuntimeError(errors)
        torch.cuda.synchronize()
        results, pauses = coverage.time_pairs(graphs, "B", ["A"], guard)
        if len(set(live)) != 1:
            raise RuntimeError("live allocation changed")
        return dict(case=name, lengths=case.q_lengths, causal=case.causal, arm=arm, seed=1472,
                    torch=str(torch.__version__), triton=triton.__version__, gpu=torch.cuda.get_device_name(),
                    live_bytes=live, pauses_s=pauses, timing=results["A"], relative_l2=errors, max_abs=absolute)

    with torch.cuda.stream(torch.cuda.Stream()):
        return coverage.measure(case, (arm,), profile=profile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.20)
    old = previous(args.before)
    for name in args.names:
        print(json.dumps(run(name, old), allow_nan=False), flush=True)
