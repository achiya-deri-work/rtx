"""Control the mean attenuation of the native SiTU gate and up outputs."""

import argparse
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import probe_tail_gate as screen

probe = screen.probe
eden = probe.job.tail.eden
original = eden._mm
identity = screen.source
DEST = screen.DEST / "gain"
PLANS = {
    "base6": ("nv", 1.006),
    "base12": ("nv", 1.012),
    "full6": ("full_xw", 1.006),
    "full12": ("full_xw", 1.012),
    "weight3": ("full_w", 1.003),
    "weight9": ("full_w", 1.009),
}
CASES = ("nv", "situ_dw", *PLANS)


def source():
    return sha256(Path(__file__).read_bytes() + identity().encode()).hexdigest()


@contextmanager
def policy(model, case):
    if case not in PLANS:
        with screen.policy(model, case):
            yield
        return
    mode, gain = PLANS[case]

    def project(a, b, warps, epilogue="plain", *aux, **kwargs):
        if epilogue == "gate_tma_row":
            # Change only the gate/up epilogue. Keep the exact original row
            # factors in packing and the local backward estimator.
            (r,) = aux
            aux = (r * gain,)
        return original(a, b, warps, epilogue, *aux, **kwargs)

    with (
        patch.object(eden, "_mm", project),
        screen.policy(model, mode) if mode != "nv" else nullcontext(),
    ):
        yield


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path, nargs="?")
    p.add_argument("--shard", type=int, choices=(0, 1))
    a = p.parse_args()
    if a.states is None and a.shard is None:

        def read():
            return validate(DEST)

        validate = screen.validate
        with (
            patch.object(screen, "validate", read),
            patch.object(screen, "source", source),
            patch.object(screen, "CASES", CASES),
            patch.object(screen, "DEST", DEST),
        ):
            screen.report()
    elif a.shard is None or a.states is None:
        p.error("Provide states and shard")
    else:
        probe.study.tail_grid.setup()
        DEST.mkdir(exist_ok=True)
        with (
            torch.cuda.stream(torch.cuda.Stream()),
            patch.object(probe.edges, "policy", policy),
            patch.object(probe.edges, "CASES", CASES),
            patch.object(probe, "source", source),
        ):
            ids = probe.job.eden_matrix.make_ids(
                probe.study.CONFIG, probe.job.TOKENS, False
            )
            new = probe.fresh()
            for seed in probe.study.SEEDS[a.shard :: 2]:
                probe.run(a.states, DEST, seed, ids, new)
