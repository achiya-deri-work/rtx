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
