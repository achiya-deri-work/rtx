# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Schedule and fragment operations adapted from rtx/kernels/pingpong.py.
"""One CTA per 128x128 output tile for the 4096x512x512 projection on SM120.

Contiguous A[M,K], B[N,K] -> K/2 bytes per row, native scale per K16.
MMA warp w -> (w % wm, w // wm), lane -> CuTe partition of 16x8 atoms
with SM120 N permutation. 256 lanes own 64 FP32 accumulators each.
Warp 8 -> TMA A/B + scales -> stage full -> all 256 readers -> release.
All readers -> BF16 C panels -> warp 0 TMA -> wait before panel reuse.
No other CTA or math group can write the same tile. No ragged dimensions.
"""

import argparse
import json
from functools import lru_cache, partial
from pathlib import Path
from unittest.mock import patch

import cutlass.utils.blackwell_helpers as sm120_utils
import torch
from cutlass import BFloat16, Float4E2M1FN, Float32, cute

from rtx.configs.pingpong import pingpong_config
from rtx.kernels.nvfp4_gemm import _fake_nvfp4_scales, compile_wide_projection
from rtx.kernels.projection_resident import ResidentStages

from . import probe_projection_wave as wave


class Cooperative(wave.OneWave):
    num_mma_warps = 8
    num_threads_per_wg = 256
    tma_load_warp_id = 8
    threads_per_cta = 384

    def _setup_attributes(self):
        op = cute.nvgpu.warp.MmaMXF4NVF4Op(self.a_dtype, self.acc_dtype, self.sf_dtype)
        self.tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.wm, 8 // self.wm, 1)),
            permutation_mnk=sm120_utils.get_permutation_mnk(
                self.tile_shape_mnk, self.sf_vec_size, False
            ),
        )
        (
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.epi_smem_layout_staged,
        ) = self._make_smem_layouts(
            self.tile_shape_mnk,
            self.epi_tile,
            self.a_dtype,
            self.a_layout,
            self.b_dtype,
            self.b_layout,
            self.ab_stage,
            self.c_dtype,
            self.c_layout,
            self.epi_stage,
            self.sf_vec_size,
            self.tiled_mma,
        )


class AsyncWave(ResidentStages, Cooperative):
    """Exercise the runtime stage loader with the original probe controls."""


@lru_cache(maxsize=32)
def compile_cooperative(p, k, ab, epi, stages, load="coop"):
    if (
        p != wave.P
        or load not in ("coop", "parallel", "async")
        or (load != "coop" and (k, ab) != (128, 4))
    ):
        raise ValueError("Expected D512 O, 4096 rows, and 4x2 warps")
    c = pingpong_config(fp4=True, tile_k=k)
    kernel = (AsyncWave if load != "coop" else Cooperative)(p, c, ab, epi, stages)
    kernel.wm = 4
    kernel.load = load

    def matrix(t, m, n):
        return cute.runtime.make_fake_tensor(t, (m, n), stride=(n, 1), assumed_align=16)

    return cute.compile(
        kernel,
        matrix(Float4E2M1FN, p.m, p.k),
        matrix(Float4E2M1FN, p.n, p.k),
        _fake_nvfp4_scales(p.m, p.k, c),
        _fake_nvfp4_scales(p.n, p.k, c),
        matrix(BFloat16, p.m, p.n),
        cute.runtime.make_fake_tensor(Float32, (2,), stride=(1,), assumed_align=4),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3 --ptxas-options '-O3 -v --maxrregcount=255'",
    )


def candidates(tma_sweep=False):
    p = wave.P
    yield "wide", compile_wide_projection(p, pingpong_config(fp4=True, tile_k=256))
    for ab in (3, 4):
        yield f"wave_{ab}", wave.compile_wave(p, 128, ab, (64, 64), 2)
    if tma_sweep:
        for k, ab in ((128, 4), (128, 3), (256, 2)):
            for epi, stages in (
                ((64, 64), 2),
                ((128, 64), 1),
                ((64, 128), 1),
                ((128, 128), 1),
                ((64, 128), 2),
                ((128, 64), 2),
            ):
                if ab * 144 * k + 2 * stages * epi[0] * epi[1] <= 96 * 1024:
                    key = f"coop_4_{k}_{ab}_{epi[0]}_{epi[1]}_{stages}"
                    yield key, compile_cooperative(p, k, ab, epi, stages)
        return
    for name in ("parallel", "async", "coop"):
        for epi, stages in (((64, 64), 2), ((128, 64), 1), ((64, 128), 1)):
            key = f"{name}_128_4_{epi[0]}_{epi[1]}_{stages}"
            print("compile", key, flush=True)
            yield key, compile_cooperative(p, 128, 4, epi, stages, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--tma-sweep", action="store_true")
    args = parser.parse_args()
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(wave, "candidates", partial(candidates, args.tma_sweep)),
    ):
        args.dest.write_text(
            json.dumps(wave.screen(), indent=2, allow_nan=False) + "\n"
        )
