"""Schedule the long, bidirectional packed MHA128 head groups."""

from contextvars import ContextVar
from dataclasses import dataclass

import torch


_FOUR_K_MAX = 4096


@dataclass(frozen=True, slots=True)
class HeadGroupSchedule:
    wait_for_main: torch.cuda.Event | None
    main_begin: torch.cuda.Event
    main_end: torch.cuda.Event
    work_table: torch.Tensor
    heads_per_group: int


head_group_schedule: ContextVar[HeadGroupSchedule | None] = ContextVar(
    "head_group_schedule", default=None,
)


def _contiguous_on(tensors, device, dtype, alignment):
    from rtx._fa4.cute_dsl_utils import _is_aligned_layout

    return all(
        t.device == device and t.dtype == dtype and t.is_contiguous()
        and _is_aligned_layout(t, alignment)
        for t in tensors
    )


def use_packed_mha128_groups(q, k, v, cu_q, cu_k, max_q, max_k, causal):
    """Select the measured 36-SM shape ranges from host metadata."""
    if not (
        not causal and q.device.type == "cuda"
        and cu_q is not None and cu_k is not None and cu_q.shape == cu_k.shape == (17,)
        and q.ndim == k.ndim == 3 and q.shape[-2:] == k.shape[-2:] == (8, 128)
        and v.shape == k.shape
        and isinstance(max_q, int) and isinstance(max_k, int)
        and (
            (7168 <= min(max_q, max_k) and max(max_q, max_k) <= 8192
             and 18432 <= q.shape[0] <= 22528 and 18432 <= k.shape[0] <= 22528)
            or (3584 <= min(max_q, max_k) and max(max_q, max_k) <= _FOUR_K_MAX
                and 40960 <= q.shape[0] <= 65536 and 40960 <= k.shape[0] <= 65536)
        )
        and _contiguous_on((q, k, v), q.device, torch.bfloat16, 16)
        and _contiguous_on((cu_q, cu_k), q.device, torch.int32, 4)
    ):
        return False

    from rtx._fa4.cute_dsl_utils import _get_device_arch_and_num_sms, get_num_sms_for_selection

    # Packed offset values and matching host bounds are caller contracts.
    # The work table is rebuilt on the device from both offsets on every replay.
    return (
        _get_device_arch_and_num_sms(q.device.index) == (120, 36)
        and get_num_sms_for_selection(q.device.index, 120) == 36
    )


def use_packed_mha128_grad_layout(q, out, dout, lse):
    return (
        q.shape == out.shape == dout.shape and lse.shape == (8, q.shape[0])
        and _contiguous_on((out, dout), q.device, torch.bfloat16, 16)
        and _contiguous_on((lse,), q.device, torch.float32, 4)
    )


def backward_packed_mha128_groups(q, k, v, out, dout, lse, cu_q, cu_k, max_q, max_k, scale):
    from rtx._fa4.interface import _flash_attn_bwd
    from .packed_grad import packed_one_head_work, packed_two_head_work

    heads_per_group = 1 if max(max_q, max_k) <= _FOUR_K_MAX else 2
    caller = torch.cuda.current_stream(q.device)
    capturing = torch.cuda.is_current_stream_capturing()
    gradients = tuple(torch.empty_like(t) for t in (q, k, v))

    # At most 127 rounding rows per sequence, with one work record per head and KV tile.
    grid = heads_per_group * ((k.shape[0] + 16 * 127) // 128)
    work = torch.empty((grid,), dtype=torch.int32, device=q.device)
    build_work = packed_one_head_work if heads_per_group == 1 else packed_two_head_work
    build_work[(17,)](cu_q, cu_k, work, grid, num_warps=1)

    operands = (q, k, v, out, dout)
    live_tensors = (*operands, lse, cu_q, cu_k, *gradients, work)
    sides = []
    previous = None
    before_previous = None
    try:
        for first in range(0, 8, heads_per_group):
            stream = caller
            if previous is not None:
                stream = torch.cuda.Stream(device=q.device)
                # PyTorch pools stream handles per device.
                while stream == caller or stream in sides:
                    stream = torch.cuda.Stream(device=q.device)
                sides.append(stream)
                # The preceding preparation has finished when its main kernel
                # begins. The next preparation can run while that kernel runs.
                stream.wait_event(previous.main_begin)
                if not capturing:
                    # Inputs can come from another allocation stream. Track all
                    # eager storage even if an exception prevents a caller join.
                    for tensor in live_tensors:
                        tensor.record_stream(stream)
            # Single-head groups leave enough CTAs to overlap two main kernels.
            # The two-head schedule still waits for the adjacent main to finish.
            dependency = before_previous if heads_per_group == 1 else previous
            schedule = HeadGroupSchedule(
                wait_for_main=None if dependency is None else dependency.main_end,
                main_begin=torch.cuda.Event(),
                main_end=torch.cuda.Event(),
                work_table=work,
                heads_per_group=heads_per_group,
            )
            heads = slice(first, first + heads_per_group)
            with torch.cuda.stream(stream):
                token = head_group_schedule.set(schedule)
                try:
                    _flash_attn_bwd(
                        *(t[:, heads] for t in operands), lse[heads],
                        cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                        max_seqlen_q=max_q, max_seqlen_k=max_k,
                        causal=False, softmax_scale=scale, deterministic=False,
                        dq=gradients[0][:, heads], dk=gradients[1][:, heads], dv=gradients[2][:, heads],
                    )
                finally:
                    head_group_schedule.reset(token)
            before_previous, previous = previous, schedule
        for stream in sides:
            caller.wait_stream(stream)
    except BaseException:
        # Join every fork before unwinding, even if a launch or a join failed.
        for stream in sides:
            try:
                caller.wait_stream(stream)
            except BaseException:
                pass
        raise
    return gradients
