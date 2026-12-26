"""Charge both packed weight transposes to backward in fresh H128 training."""

import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import experimental_situ_moe as moe
from rtx.kernels import situ_square_weights as square

from . import compare_situ_deferred as late
from . import compare_situ_pair_peak as study
from . import situ_delay_bank as bank


class ForwardBank(bank.Single):
    # The non-joint second grid passes the full five-buffer tuple too.
    kernel = square.SquareWeights.kernel


capture = study.capture
pack = moe._overlap_square


@torch.library.custom_op("rtx_study::delay_h128", mutates_args=(), device_types="cuda")
def transpose(
    x: torch.Tensor,
    sf: torch.Tensor,
    experts: int,
    gate: bool,
    panel: int,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape[0], x.shape[1] * 2
    d = {64: 1024, 128: 768}[experts]
    assert (m, k, panel) == (
        (experts * 256, d, 0) if gate else (experts * d, 128, d // 2)
    )
    assert x.data_ptr() % 16 == 0 and dy.shape[-1] == d
    bank._check_buffers(
        x.device,
        [x, sf],
        [((m, k // 2), torch.uint8), ((m, k // 16), torch.float8_e4m3fn)],
    )
    out = bank.vector_fake(x, sf, experts, gate, panel, dy)
    bank.launch(
        bank.VectorTranspose(m // experts, k, gate, True, panel), m, k, x, sf, *out
    )
    return out


transpose.register_fake(bank.vector_fake)


def rows_only(*args):
    assert args[11] and not args[9]
    out = list(pack(*args))
    for pos in (2, 6):
        out[pos + 2] = out[pos].view_as(out[pos])
        out[pos + 3] = out[pos + 1].view_as(out[pos + 1])
    return out


def build(key, variant, plan, work):
    if key == "mx":
        return capture(key, variant, plan, work)
    if key == "prior":
        return capture("nv", variant, plan, work)
    with (
        patch.object(square, "StreamingSquareWeights", partial(ForwardBank, height=64)),
        patch.object(moe, "_overlap_square", rows_only),
        patch.object(moe, "_SiTU", late.Deferred),
        patch.object(late, "ORDERED", True),
        patch.object(late, "transpose", transpose),
    ):
        return capture(key, variant, plan, work)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--case", type=int, choices=(3, 6))
    a = p.parse_args()
    data = {
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "reverse": a.reverse,
        "prior": "pair, both layouts in forward",
        "nv": "pair, both transposes in backward with dy dependency",
        "cases": [],
    }
    if a.dest.exists():
        raise FileExistsError(a.dest)
    with torch.cuda.stream(torch.cuda.Stream()), patch.object(study, "capture", build):
        for i in [a.case] if a.case else ((3, 6) if a.reverse else (6, 3)):
            data["cases"].append(study.run(i, "pair", a.reverse))
            a.dest.write_text(json.dumps(data, allow_nan=False))
