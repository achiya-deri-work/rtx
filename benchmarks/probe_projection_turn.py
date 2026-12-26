"""Single-tile warp schedule and fixed-scale handoff on SM120."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch

from . import probe_projection_cooperative as coop
from . import probe_projection_overlay as study


@lru_cache(maxsize=48)
def compile_turn(stages, skip, fixed, producer, consumer, m=64, n=64, slots=2):
    if not hasattr(coop.Cooperative, "math_unroll"):
        raise RuntimeError(
            "Apply docs/nvfp4_goal/projection_direct/handoff/turn/unroll.patch "
            "in a disposable checkout before running this experiment."
        )

    class Once(coop.Cooperative):
        wait_for_pack = True
        fixed_projection_scale = fixed
        single_turn = skip
        launch_unroll = producer
        math_unroll = consumer

    with patch.object(coop, "Cooperative", Once):
        return coop.compile_cooperative.__wrapped__(study.P, 128, stages, (m, n), slots)


def plans(stages):
    for skip in (True, False):
        for fixed in (True, False):
            for producer, consumer in ((1, 1), (4, 3), (4, 1), (1, 3)):
                yield stages, skip, fixed, producer, consumer
    if stages == 3:
        for m, n, slots in ((64, 128, 2), (128, 128, 1), (128, 64, 2)):
            for u in (1, 4):
                yield stages, True, True, u, 1, m, n, slots


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--stages", type=int, choices=(3, 4), required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(study, "schedules", lambda: plans(a.stages)),
        patch.object(study, "compile_overlay", compile_turn),
    ):
        a.out.write_text(
            json.dumps(study.screen(a.stages, 8, False), indent=2, allow_nan=False)
        )
