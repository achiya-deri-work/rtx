"""Compare paired schedules to 3b1dba3 with the same inputs and a BF16 FA2 reference."""
import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import triton

import rtx._qk_mxfp8_attention as mx
import rtx._qk_mxfp8_pv as pv
from rtx.kernels import qk_mxfp8_projection as projection
from survey_mxfp8_training import coverage, recipe, workload

CONTROL = "3b1dba3d163fa86eae9d048acf80e2af5f252e35"


def previous(directory, repo):
    def load(name):
        source = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{CONTROL}:{name.replace('.', '/')}.py"]
        )
        # Separate dispatcher names allow both CUDA graphs to coexist in one process.
        package, basename = name.rsplit(".", 1)
        path = directory / (basename + ".py")
        path.write_bytes(source.replace(b"rtx::", b"control_3b1dba3::"))
        spec = importlib.util.spec_from_file_location(f"{package}.control_{basename}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    kernels = load("rtx.kernels.qk_mxfp8_packed")
    forward = load("rtx._qk_mxfp8_pv")
    backward = load("rtx._qk_mxfp8_attention")
    forward.packed_forward = kernels.packed_forward
    backward.packed_backward = kernels.packed_backward

    def previous_forward(q, *args, paired, **kwargs):
        return forward.mx_pv_forward(q, *args, encoder=paired and q.size(-1) == 64,
                                     square_codes=paired and q.size(-1) == 128, **kwargs)

    return previous_forward, backward._packed_backward_op, load("rtx.kernels.qk_mxfp8_projection").dgrad_zero_dq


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
        current = pv.mx_pv_forward, mx._packed_backward_op, projection.dgrad_zero_dq
        for key, (forward, backward, dgrad) in (("A", old), ("B", current)):
            with (patch.object(pv, "mx_pv_forward", forward), patch.object(mx, "_packed_backward_op", backward),
                  patch.object(projection, "dgrad_zero_dq", dgrad)):
                step(arm)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    values[key] = step(arm)
                graphs[key] = graph
                for _ in range(5):
                    graph.replay()
        ref = step("fa2")
        distance = {k: coverage.differences(v, ref)[0] for k, v in values.items()}
        errors, absolute = coverage.differences(values["B"], values["A"])
        if max(errors.values()) > .001 or any(distance["B"][k] > x + .0005 for k, x in distance["A"].items()):
            raise RuntimeError((name, errors, distance))
        torch.cuda.synchronize()
        results, pauses = coverage.time_pairs(graphs, "B", ["A"], guard)
        if len(set(live)) != 1:
            raise RuntimeError("live allocation changed")
        return dict(case=name, lengths=case.q_lengths, causal=case.causal, arm=arm, seed=1472,
                    torch=str(torch.__version__), triton=triton.__version__, gpu=torch.cuda.get_device_name(),
                    live_bytes=live, pauses_s=pauses, timing=results["A"], relative_l2=errors,
                    max_abs=absolute, relative_l2_vs_fa2=distance)

    with torch.cuda.stream(torch.cuda.Stream()):
        return coverage.measure(case, (arm, "fa2"), {"fa2": coverage.backend_api("fa2", None)[0]}, profile=profile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.25)
    with tempfile.TemporaryDirectory() as directory:
        old = previous(Path(directory), args.repo)
        for name in args.names:
            print(json.dumps(run(name, old), allow_nan=False), flush=True)
