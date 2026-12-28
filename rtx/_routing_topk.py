"""Shared row selection for flat and packed hard routing."""
import torch


@torch.library.custom_op('rtx_routing::packed_row_topk',mutates_args=('values','ids'),device_types='cuda')
def _packed_row_topk(src:torch.Tensor,values:torch.Tensor,ids:torch.Tensor,n:int,e:int,k:int)->None:
    from .runtime import load_kernel_symbol
    if (not 1<=k<=e<=1024 or n<=0 or n*e>=2**31
            or src.shape!=(n*e,) or values.shape!=(n*k,) or ids.shape!=values.shape
            or src.dtype!=torch.float32 or values.dtype!=src.dtype or ids.dtype!=torch.int64
            or any(t.device!=src.device or not t.is_contiguous() for t in (src,values,ids))):
        raise ValueError('Expected contiguous FP32 rows and FP32/int64 top-k outputs')
    with torch.cuda.device(src.device):
        fn=load_kernel_symbol('routing_topk','compile_select')(n,e,k)
        fn(src,values,ids)


@_packed_row_topk.register_fake
def _packed_row_topk_fake(src,values,ids,n,e,k):pass


def _select_row(matrix,k,warp=False):
    # The packed warp path and the wide flat CTA path share this operator.
    # The repair pool may request twice the model top-k.
    n,e=matrix.shape
    if not warp:
        return matrix.topk(k,dim=1)
    values=matrix.new_empty((n,k))
    ids=torch.empty((n,k),dtype=torch.int64,device=matrix.device)
    _packed_row_topk(matrix.contiguous().view(-1),values.view(-1),ids.view(-1),n,e,k)
    return values,ids


def _repair_targets(pv,pt,pos,phase,k,stage,warp=False):
    # Keep the original top-k and its ordering even at the phase boundary:
    # recomputing a narrower top-k is not equivalent when scores tie.
    if stage=='early':return pt[:,:k],pv[:,:k]
    ph=(pos[:,None]*1103515245+pt*12345+pos[:,None]*pt*1013904223+
        phase*(pt*2654435761+2246822519))%104729
    _,diverse=_select_row(ph.float().masked_fill(~pv.isfinite(),float('-inf')),k,warp)
    ids,values=pt.gather(1,diverse),pv.gather(1,diverse)
    if stage=='late':return ids,values
    return torch.where(phase>=16,ids,pt[:,:k]),torch.where(phase>=16,values,pv[:,:k])


@torch.library.custom_op("rtx_routing::repair_four", mutates_args=(), device_types="cuda")
def repair_four(scores: torch.Tensor, tie: torch.Tensor, current: torch.Tensor,
                deficit: torch.Tensor, pool_rows: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask and select early repair proposals in one warp per token."""
    from .runtime import load_kernel_symbol

    n, e = scores.shape
    if not (0 < n and 16 <= e <= 128 and n * e < 2**31 and tie.shape == (pool_rows or n, e)
            and 0 <= pool_rows <= n and n % (pool_rows or n) == 0
            and current.shape == (n, 4) and deficit.shape == (n // (pool_rows or n) * e,)
            and scores.dtype == tie.dtype == torch.float32
            and current.dtype == deficit.dtype == torch.int64
            and all(t.device == scores.device and t.is_contiguous()
                    for t in (scores, tie, current, deficit))):
        raise ValueError("Invalid four-way repair state")
    with torch.cuda.device(scores.device):
        values = scores.new_empty((n, 4))
        ids = torch.empty_like(current)
        fn = load_kernel_symbol("routing_topk", "compile_repair_four")(
            pool_rows, width=max(32, 1 << (e - 1).bit_length()))
        fn(tuple(t.view(-1) for t in (scores, tie, current, deficit)),
           values.view(-1), ids.view(-1), n, e, 16)
    return ids, values


@repair_four.register_fake
def _repair_four_fake(scores, tie, current, deficit, pool_rows=0):
    return torch.empty_like(current), scores.new_empty(current.shape)


@torch.library.custom_op("rtx_routing::repair_max", mutates_args=(), device_types="cuda")
def repair_max(scores: torch.Tensor, tie: torch.Tensor, current: torch.Tensor,
               loads: torch.Tensor, threads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Four early proposals for active rows. Masked IDs carry no assignment."""
    from .runtime import load_kernel_symbol

    n, e = scores.shape
    if not (32 <= e <= 128 and e % 4 == 0 and threads in (64, 128, 256)
            and 0 < n and n * e < 2**31 and n % (threads // 32) == 0 and n * 4 % e == 0
            and tie.shape == scores.shape and current.shape == (n, 4) and loads.shape == (e,)
            and scores.dtype == tie.dtype == torch.float32
            and current.dtype == loads.dtype == torch.int64
            and all(t.device == scores.device and t.is_contiguous()
                    for t in (scores, tie, current, loads))):
        raise ValueError("Invalid warp repair state")
    with torch.cuda.device(scores.device):
        ids, values = torch.empty_like(current), scores.new_empty(current.shape)
        fn = load_kernel_symbol("routing_parallel", "compile_max")(
            e, threads, True, True, 1, None, 0, 0, 0)
        # The phase argument is unused for the exact, unperturbed selector.
        fn(tuple(t.view(-1) for t in (scores, tie, current, loads, loads)),
           values.view(-1), ids.view(-1), n, e, 16)
    return ids, values


@repair_max.register_fake
def _repair_max_fake(scores, tie, current, loads, threads):
    return torch.empty_like(current), scores.new_empty(current.shape)
