"""Opt-in dual packing of expert weights and products for the five-model panel."""

import argparse
from unittest.mock import patch

from rtx._nvfp4_expert_dual import DualExperts


def use_dual(save_product):
    def apply(x, gu, down, route, mode, activation):
        if mode != "amax" or activation != "silu":
            raise ValueError("Only the AMAX SwiGLU panel is supported")
        return DualExperts.apply(x, gu, down, *route, save_product)

    return apply


def main():
    import sys

    from rtx import moe

    from . import profile_model_panel

    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("control", "packed", "recompute"))
    args, rest = parser.parse_known_args()
    target = (
        moe._prepared_nvfp4
        if args.variant == "control"
        else use_dual(args.variant == "packed")
    )
    with (
        patch.object(moe, "_prepared_nvfp4", target),
        patch.object(sys, "argv", [sys.argv[0], *rest]),
    ):
        profile_model_panel.main()


if __name__ == "__main__":
    main()
