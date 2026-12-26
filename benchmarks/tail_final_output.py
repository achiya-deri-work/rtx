"""Change dX and dW of the last attention output projection, leaving its forward intact."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import tail_directions as d
from . import tail_margins
from . import tail_precision as study
from . import tail_projection_split as split

ARM = "last_o_bwd"
FAMILIES = {ARM: ("nv", "mx_last_o_bwd", "nv")}
job = study.job


def source():
    return sha256(Path(__file__).read_bytes() + d.source().encode()).hexdigest()


@contextmanager
def experiment():
    configure = study._configure
    read = study.read

    def build(model, arm):
        if arm != ARM:
            return configure(model, arm)
        a = model.layers[-1].self_attn
        if type(a.out_proj) is not job.tail.Linear or a.out_proj.precision != "nv":
            raise ValueError("Expected an NVFP4 output")
        a.out_proj = d.Direction(a.out_proj, "sync_fwd")
        return model

    def checked(root, arm, seed):
        r = read(root, arm, seed)
        if arm == ARM:
            ref = read(root, "pre", seed)
            study.match(r, ref)
            if (
                r["split_source"] != source()
                or r["rng"] != ref["rng"]
                or r["records"][0] != ref["records"][0]
                or r["final"] == ref["final"]
            ):
                raise ValueError(
                    "Last projection intervention changed controls or was inactive"
                )
        return r

    with (
        patch.dict(study.ARMS, FAMILIES),
        patch.object(study, "_configure", build),
        patch.object(study, "read", checked),
        patch.object(split, "source", source),
        patch.object(split, "SPLIT", FAMILIES),
    ):
        yield


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p.add_argument("--root", type=Path, default=study.ROOT)
    args = p.parse_args()
    study.tail_grid.setup()
    tail_margins.check(args.root)
    with experiment(), torch.cuda.stream(torch.cuda.Stream()):
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        for seed in study.SEEDS[args.shard :: 2]:
            split.train(args.root, ARM, seed, ids)
            study.read(args.root, ARM, seed)
