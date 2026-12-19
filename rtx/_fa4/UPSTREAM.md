# FlashAttention-4 CuTe runtime in RTX

The runtime comes from `flash_attn/cute` in Dao-AILab/flash-attention, commit
`064643897f27c3d7b2058743d9e4dbdbf0d66325` (pull request 3109). The
accompanying LICENSE and AUTHORS are copied from that directory. The file-level
copyright notices are retained. [Upstream source](https://github.com/Dao-AILab/flash-attention/tree/064643897f27c3d7b2058743d9e4dbdbf0d66325/flash_attn/cute)

To reproduce the original integration from that commit, apply the cumulative
`docs/fa4_sm120_packed_query_split.patch` from the RTX source tree at the
FlashAttention repository root with `git apply`. The patch has SHA-256
`258dce8c69cf6b71e25cabe3bc37ffbb540d8b994039dcffa599bf36417bf916`.
The wheel installs the same patch under `share/rtx-blackwell/patches` in the
environment's data directory.
It changes the packed GQA backward launch and adds fused Triton gradient
preparation and conversion in `sm120/packed_grad.py`.

Copy the Python source files reachable through imports from
`flash_attn.cute.interface`, including function-local and conditional imports.
The shared interface imports kernels for several GPU families at module load.
Keep its Python import dependencies so that each launcher remains traceable to
the pinned version. Rename `flash_attn.cute` to `rtx._fa4` throughout the copied
Python files and supply a private package initializer. In `interface.py`,
replace the process-wide architecture override/cache and its parser with the
capability of the current CUDA device. The RTX launcher selects the input
tensor's device for each call.

For CuTe DSL 4.9, RTX uses the new memory and tensor utility namespaces
and records the compiler selection in the compiled object fingerprint.
When both auxiliary fields are absent, SM120 launchers pass `None` at
compile and call time. The JIT functions construct the empty `AuxData`
internally so the compiler can resolve the signature.

RTX also carries later SM120 schedule changes in its private copy. In
`sm120/bwd_runtime.py` the short-GQA host bounds cover two longer packed
sequences and a narrow tile serves short D64 MHA. In `sm120/flash_fwd.py`
the 32-by-64 D64 tile supports two consumer warps. RTX selects this dense
forward tile in `_fa4_backend.py` for the qualified 36-SM shapes. For medium
B16 causal GQA on this GPU, `sm120/packed_grad.py` sorts the query lengths
on device and `sm120/flash_bwd.py` passes the resulting IDs to the existing
variable-length tile scheduler. Medium causal B16 at D64 uses a 32-by-128
TMA backward tile for the qualified 36-SM MHA and GQA shapes. [Performance evidence](../../docs/fa4_ordinary_training_goal.md)

RTX's separate `rtx/_fa4_sink.py` implements the sink-enabled forward pass
in Triton. Each row starts with the sink logit as its maximum, a denominator
of one, and a zero numerator. A disabled sink starts with zero mass. The
kernel merges real QK tiles into those statistics, writes one BF16 output,
and returns the inclusive natural-log LSE. Sink backward uses RTX Triton kernels
in the same file. They recompute centered real-key probabilities, express each
dO·V relative to a maximum-score key, and reduce dQ, dK, dV and the sink
gradient with a fixed tile ownership. The ordinary attention backward uses the
pinned CuTe runtime.
