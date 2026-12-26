"""Opt-in counts for hard routing with trusted E32 assignments."""

import torch


@torch.library.custom_op(
    "rtx_experimental::routing_counts", mutates_args=(), device_types="cuda"
)
def counts(ids: torch.Tensor, threads: int, items: int) -> torch.Tensor:
    from .runtime import load_kernel_symbol

    if ids.dtype != torch.int64 or not ids.is_contiguous():
        raise ValueError("Expected contiguous int64 assignments")
    with torch.cuda.device(ids.device):
        factory = load_kernel_symbol("routing_counts", "compile_counts")
        launch = factory(ids.numel(), threads, items)
        out = ids.new_zeros(32) if items else ids.new_empty(32)
        launch(ids.view(-1), out)
    return out


@counts.register_fake
def _fake_counts(ids, threads, items):
    return ids.new_empty(32)
