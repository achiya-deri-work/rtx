"""Compiler-visible MoE storage and allocation-free expert launch sequences.

The public autograd wrapper owns allocations and logical views. The private
mutation op owns only CUDA launches. Scratch arenas have one canonical dtype:
cross-dtype aliases are not safe under Torch 2.13 functionalization.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import math
from threading import RLock

import torch

from .runtime import BoundedCache


_COMPILED=BoundedCache(128)
_COMPILE_LOCK=RLock()


@dataclass(frozen=True)
class Buffer:
    shape: tuple
    dtype: torch.dtype
    birth: int
    output: bool = False


class Builder:
    def __init__(self, shape, config, phase):
        # Experimental handoff to a compiler-visible reduction with shared SiTU.
        self.slot_output = phase in ('slots_situ_product_forward', 'slots_situ_product_backward')
        if self.slot_output:
            if (config.training_state != 'gate_up_bf16' or not config.save_expert_output
                    or config.family != 'grouped_prepared'
                    or config.prepared.forward_row_layout == 'compact'
                    or config.prepared.forward_engine == 'onchip'
                    or config.prepared.active_prefix):
                raise ValueError("Slot handoff requires saved full-row SiTU outputs")
            phase = phase.removeprefix('slots_')
        self.reuse_situ = phase in ('reuse_situ_product_forward', 'reuse_situ_product_backward',
                                    'reuse_product_forward', 'reuse_product_backward')
        if self.reuse_situ:
            phase = phase.removeprefix('reuse_')
        self.frozen_situ = phase == 'situ_frozen_forward'
        if self.frozen_situ:
            phase = 'forward'
        self.situ_product = phase in ('situ_product_forward', 'situ_product_backward')
        if self.situ_product:
            if not config.gate_up_state:
                raise ValueError("MXFP8 SiTU needs saved gate and up")
            phase = phase.removeprefix('situ_')
        self.product = phase in ('product_forward', 'product_backward')
        self.shape,self.config,self.phase=shape,config,phase.removeprefix('product_')
        self.buffers=[];self.steps=[];self.outputs=[]
        self.active_capacity=None
        self.saved_gu=()
        self.route_partials=None
        self.gate_up_state=config.gate_up_state if self.product else ''
        self.save_output=self.product and config.save_expert_output

    def tensor(self,shape,dtype=torch.bfloat16,*,output=False):
        ref=len(self.buffers)
        if math.prod(shape)>=2**31:
            raise ValueError('Physical expert buffer exceeds native signed index range')
        self.buffers.append(Buffer(tuple(shape),dtype,len(self.steps),output))
        if output:self.outputs.append(ref)
        return ref

    def step(self,module,symbol,parameters,arguments):
        self.steps.append((module,symbol,parameters,arguments))

    def movement(self,source,out,kind,extra=None,auxiliary=None):
        n,d,e,c,k,h=self.shape
        cs=self.config.prepared.physical_capacity(c) if self.config.family=='grouped_prepared' else c
        placeholder=out if kind in ('gather','slot_dy') else source
        arguments=(source,-4,-6,-5,placeholder if extra is None else extra,out,
                   -5 if auxiliary is None else auxiliary)
        if kind in ('combine','dx') and getattr(self.config,kind+'_reduce_engine')=='token':
            self.step('mxfp8_moe_token_reduce','compile_token_reduce',
                      (n,d,e,c,k,self.config.movement_threads,kind,cs,
                       getattr(self.config,kind+'_vector_width'),
                       getattr(self.config,kind+'_lanes_per_token')),arguments)
            return
        mask=(True,) if self.active_capacity is not None and kind=='route_grad' else ()
        self.step('mxfp8_moe','compile_movement',
                  (n,d,e,c,k,self.config.movement_threads,kind,
                   self.config.gather_mode if kind=='gather' else 'flat',cs,*mask),
                  arguments)

    def prepare_active_capacity(self):
        n,_,e,c,k,_=self.shape
        self.active_capacity=self.tensor((1,),torch.int32)
        self.step('mxfp8_moe_active','compile_active_prefix',(n,e,c,k),(-6,self.active_capacity))

    def recompute_alignment(self):
        p=self.config.prepared
        # TMA reads full row tiles up to the static descriptor boundary.
        # Produce each consumer's complete last tile (not merely real rows).
        route_rows=(p.route_gradient_gemm or p.down).tile_m if p.route_gradient_epilogue=='fused' else 1
        return math.lcm(p.recompute.tile_m,p.down.tile_m,p.gate_dx.tile_m,route_rows)

    def prepare(self,operands):
        # operands: (reference, batch_count, source_rows, source_cols,
        #            orientation, interleave, explicit_batch_count)
        e=self.shape[2];p=self.config.prepared
        specs=[];sources=[];packed=[];scales=[];result=[]
        for ref,batches,rows,k,orientation,interleave,explicit in operands:
            if self.save_output and self.phase=='backward' and ref==-3 and orientation=='row':
                # Only the route replay needs rowwise down weights.
                result.append(None)
                continue
            if orientation=='transpose':rows,k=k,rows
            width=(k+31)//32*32
            spec=(rows,k,orientation,interleave)
            specs.append((*spec,batches) if explicit else spec)
            sources.append(ref)
            packed.append(self.tensor((batches*rows,width),torch.float8_e4m3fn))
            scales.append(self.tensor((batches*rows,width//32),torch.uint8))
            result.append((packed[-1],scales[-1]))
        self.step('mxfp8_moe_buffers','compile_expert_quant',
                  (e,tuple(specs),p.quant,p.transpose_mode,p.quant_grid,p.transpose_warp_tokens,p.transpose_warp_raster),
                  (sources[0],tuple(sources),tuple(packed),tuple(scales)))
        return tuple(result)

    def pair(self,rows,k):
        e=self.shape[2];width=(k+31)//32*32
        return (self.tensor((e*rows,width),torch.float8_e4m3fn),
                self.tensor((e*rows,width//32),torch.uint8))

    def prepare_backward_weights(self):
        n,d,e,_,_,h=self.shape;p=self.config.prepared
        from .configs.moe_backward import backward_weight_quant_rejection
        why=backward_weight_quant_rejection(n,d,e,h,p.quant,p.quant_grid,p.weight_tile_rows,
            p.weight_tile_cols,p.weight_load_values,p.weight_store_bits,p.weight_warps,p.weight_raster)
        if why:raise ValueError(f'Illegal paired weight preparation: {why}')
        width=(d+31)//32*32
        qx=(self.tensor((n,width),torch.float8_e4m3fn),self.tensor((n,width//32),torch.uint8))
        qgu,qd,qdt,qgut=self.pair(2*h,d),self.pair(d,h),self.pair(h,d),self.pair(d,2*h)
        self.step('mxfp8_moe_weight_quant','compile_backward_weight_quant',
            (n,d,e,h,p.quant,p.quant_grid,p.weight_tile_rows,p.weight_tile_cols,p.weight_load_values,
             p.weight_store_bits,p.weight_warps,p.weight_raster),
            (-1,-2,-3,*qx,*qgu,*qd,*qdt,*qgut))
        return qx,qgu,qd,qdt,qgut

    def gemm(self,a,b,out,stage,m,n,k,kind='linear',aux=None):
        from .kernels.mxfp8 import MXFP8Problem
        p=self.config.prepared
        transport=p.transports[('gate_up','down','recompute','down_dx','down_dw','gate_dx','gate_dw').index(stage)]
        split=getattr(p,stage+'_splits',1)
        if stage in ('gate_dw','down_dw') and getattr(p,stage+'_engine')=='persistent':
            active=(True,) if self.active_capacity is not None else ()
            prefix=(self.active_capacity,) if self.active_capacity is not None else ()
            self.step('mxfp8_moe_persistent_dw','compile_persistent_dw',
                (self.shape[2],MXFP8Problem(m,n,k),getattr(p,stage),
                 getattr(p,stage+'_reuse_axis'),getattr(p,stage+'_reuse_tiles'),*active),
                (a[0],b[0],a[1],b[1],out,*prefix))
            return
        target=out
        if split>1:
            target=self.tensor((self.shape[2]*split*m,n),torch.float32)
        prefix_parameters=prefix_arguments=()
        if self.active_capacity is not None:
            if stage in ('down_dw','gate_dw'):
                prefix_parameters=(0,True)
            elif stage in ('gate_up','down','down_dx','gate_dx'):
                alignment=(p.down.tile_m if stage=='gate_up' else
                           self.recompute_alignment() if stage=='down_dx' else 1)
                prefix_parameters=(alignment,False)
            if prefix_parameters:
                prefix_arguments=(self.active_capacity,)
        parameters=(self.shape[2],MXFP8Problem(m,n,k),getattr(p,stage),kind,transport,split,*prefix_parameters)
        if stage=='gate_up' and self.gate_up_state:
            parameters=(*parameters,0,False,'legacy',self.gate_up_state)
            if self.situ_product:
                parameters=(*parameters,True)
            self.saved_gu=(self.pair(2*m,n//2) if self.gate_up_state=='mxfp8'
                           else (self.tensor((self.shape[2]*m,n)),))
            aux=(aux,self.saved_gu if len(self.saved_gu)==2 else self.saved_gu[0])
        elif stage=='gate_up' and self.frozen_situ:
            parameters=(*parameters,0,False,'legacy','',True)
        elif stage=='gate_up' and p.forward_glu_engine!='legacy':
            parameters=(self.shape[2],MXFP8Problem(m,n,k),getattr(p,stage),kind,transport,split,
                        *(prefix_parameters or (0,False)),p.forward_glu_engine)
        self.step('mxfp8_moe_buffers','compile_expert_packed_gemm',parameters,
                  (a[0],b[0],a[1],b[1],target,target if aux is None else aux,*prefix_arguments))
        if split>1:
            self.step('mxfp8_moe_prepared','compile_expert_dw_reduce',
                (self.shape[2],m,n,split,p.dw_reduce_threads,p.dw_reduce_vector),(target,out))

    def forward_operands(self,copy_bf16):
        n,d,e,c,k,h=self.shape;p=self.config.prepared;cs=p.physical_capacity(c)
        once=p.input_preparation!='gather_bf16'
        gathered=self.tensor((e*cs,d)) if copy_bf16 or not once else -1
        if self.frozen_situ or self.reuse_situ:
            # Weights are packed once in the snapshot. Both scale grids are
            # inputs, independent of the temporary activation buffers.
            if not once or copy_bf16:
                raise ValueError('Frozen SiTU uses packed input gathering')
            (global_x,)=self.prepare(((-1,1,n,d,'row',False,True),))
            return gathered,self.gather_packed(global_x,gathered,False),(-2,-7),(-3,-8)
        if once:
            global_x,qgu,qd=self.prepare(((-1,1,n,d,'row',False,True),
                (-2,e,2*h,d,'row',True,False),(-3,e,d,h,'row',False,False)))
            qx=self.gather_packed(global_x,gathered,copy_bf16)
        else:
            self.movement(-1,gathered,'gather')
            qx,qgu,qd=self.prepare(((gathered,e,cs,d,'row',False,False),
                (-2,e,2*h,d,'row',True,False),(-3,e,d,h,'row',False,False)))
        return gathered,qx,qgu,qd

    def gather_packed(self,global_x,gathered,copy_bf16,emit_index=False):
        n,d,e,c,k,h=self.shape;p=self.config.prepared;cs=p.physical_capacity(c)
        qx=self.pair(cs,d)
        extra=parameters=()
        if p.bounded_gather:
            if self.phase=='forward':parameters=(p.down.tile_m,p.gate_up.tile_m,(),False)
            else:parameters=(self.recompute_alignment(),p.recompute.tile_m,
                             (p.down_dw.tile_k,p.gate_dw.tile_k),not (p.bounded_dy and p.bounded_xt))
            extra=(self.active_capacity,)
        self.step('mxfp8_moe_buffers','compile_packed_input_gather',
                  (n,d,e,c,k,cs,self.config.movement_threads,p.quant.scale_layout,copy_bf16,emit_index,*parameters),
                  (global_x[0],global_x[1],-1,-4,-6,qx[0],qx[1],gathered if copy_bf16 or emit_index else -1,*extra))
        return qx

    def reblock_product(self, cs, h):
        # Saved E4M3 data and row scales are inputs 7 and 8 after dY.
        # Complete blocks stay within one expert even with padded capacity.
        qht=self.pair(h,cs)
        self.step('mxfp8_saved_dw','compile_expert_reblock',(self.shape[2],cs,h),(-8,-9,*qht))
        return qht

    def projections(self,qx,qgu,qd,capacity=None):
        n,d,e,c,k,h=self.shape;p=self.config.prepared
        cs=p.physical_capacity(c) if capacity is None else capacity
        if self.product and self.phase=='backward':
            qh=(-8,-9)
        else:
            qh=self.pair(cs,h)
            self.gemm(qx,qgu,qh[0],'gate_up',cs,2*h,(d+31)//32*32,'glu',qh[1])
        if self.phase=='backward' and self.save_output:
            return -10,qh
        down_scales=qh[1]
        if p.quant.scale_layout=='mma128':
            down_scales=self.tensor((e*cs,((h+31)//32)),torch.uint8)
            flat_source=self.alias(qh[1],(e*cs*((h+31)//32),))
            flat_destination=self.alias(down_scales,(e*cs*((h+31)//32),))
            self.step('mxfp8_moe_buffers','compile_native_hidden_scales',(e,cs,(h+31)//32*32),(flat_source,flat_destination))
        out=self.tensor((e*cs,d))
        self.gemm((qh[0],down_scales),qd,out,'down',cs,d,(h+31)//32*32)
        return out,qh

    def compact_forward(self):
        from ._moe_compact_layout import compact_forward_capacity
        n,d,e,c,k,h=self.shape;p=self.config.prepared
        cc=compact_forward_capacity(n,p.compact_pool_count,e,k,p.physical_capacity(c),
                                    math.lcm(32,p.gate_up.tile_m,p.down.tile_m))
        global_x,qgu,qd=self.prepare(((-1,1,n,d,'row',False,True),
            (-2,e,2*h,d,'row',True,False),(-3,e,d,h,'row',False,False)))
        original_to_compact=self.tensor((e,c),torch.int32)
        compact_to_original=self.tensor((e,cc),torch.int32)
        counts=self.tensor((e,),torch.int32)
        self.step('mxfp8_moe_compact','compile_compact_route',(n,e,c,k,cc),
                  (-4,-6,original_to_compact,compact_to_original,counts))
        qx=self.pair(cc,d)
        self.active_capacity=self.tensor((1,),torch.int32)
        self.step('mxfp8_moe_compact','compile_compact_gather',
                  (n,d,e,c,cc,self.config.movement_threads),
                  (*global_x,-4,compact_to_original,counts,*qx,self.active_capacity))
        out,_=self.projections(qx,qgu,qd,cc)
        result=self.tensor((n,d),torch.float32,output=True)
        self.step('mxfp8_moe_compact','compile_compact_combine',
                  (n,d,e,c,k,cc,self.config.movement_threads,self.config.combine_reduce_engine,
                   self.config.combine_vector_width,self.config.combine_lanes_per_token),
                  (out,-6,-5,original_to_compact,result))
        return self

    def build(self):
        from .configs.moe_backward import token_reduce_rejection
        if self.phase in ('situ_pack','situ_train_pack'):
            _,d,e,_,_,h=self.shape
            operands=((-1,e,2*h,d,'row',True,False),(-2,e,d,h,'row',False,False))
            if self.phase=='situ_train_pack':
                # The adjoint uses normals along a different reduction axis.
                # Quantize both transposes directly from the BF16 matrices.
                operands+=((-2,e,d,h,'transpose',False,False),(-1,e,2*h,d,'transpose',False,False))
            for ref in references(self.prepare(operands)):
                self.buffers[ref]=replace(self.buffers[ref],output=True)
                self.outputs.append(ref)
            return self
        if self.product:
            from ._moe_saved import product_rejection
            if reason:=product_rejection(self.config,self.shape):
                raise ValueError(reason)
        if reason:=token_reduce_rejection(self.config,self.shape,self.phase):
            raise ValueError(f'Illegal movement plan: {reason}')
        if self.config.family!='grouped_prepared':
            p=self.config.prepared
            if p.bounded_gather or p.bounded_dy or p.bounded_xt or p.forward_row_layout!='original':
                raise ValueError('New preparation/layout policies require the prepared expert family')
            return self.legacy()
        n,d,e,c,k,h=self.shape;p=self.config.prepared;cs=p.physical_capacity(c)
        if reason:=p.bounded_preparation_rejection('forward' if self.phase=='forward' else 'train'):
            raise ValueError(f'Illegal bounded preparation plan: {reason}')
        if reason:=p.compact_forward_rejection(self.shape):
            raise ValueError(f'Illegal compact forward plan: {reason}')
        if p.forward_glu_engine!='legacy':
            from .autotune.moe import problems
            if reason:=p.rejection(problems(self.shape),'forward'):
                raise ValueError(f'Illegal forward GLU plan: {reason}')
        if self.phase!='forward' and (p.gate_dw_engine!='packed' or p.down_dw_engine!='packed'
                or p.route_gradient_gemm is not None or p.route_gradient_loader!='accumulator'
                or p.joint_recompute_engine=='split_warp' or p.weight_preparation!='separate'):
            # Explicit autotune='off' policies must obey the same static
            # contracts as tuner proposals, before any scratch is allocated.
            from .autotune.moe import problems
            if reason:=p.rejection(problems(self.shape),'train'):
                raise ValueError(f'Illegal backward ownership plan: {reason}')
        if p.active_prefix:
            reason=p.active_prefix_rejection(self.phase)
            if reason:raise ValueError(f'Illegal active-prefix plan: {reason}')
            if self.phase!='forward' or p.forward_row_layout!='compact':self.prepare_active_capacity()
        if self.phase=='forward':
            if p.forward_row_layout=='compact':return self.compact_forward()
            if p.forward_engine=='onchip':
                from .kernels.mxfp8 import MXFP8Problem
                gathered=self.tensor((e*cs,d));self.movement(-1,gathered,'gather')
                out=self.tensor((e*cs,d))
                self.step('mxfp8_moe_onchip','compile_onchip_experts',
                    (e,MXFP8Problem(cs,2*h,d),self.config.gate_up,self.config.down,d,
                     self.config.onchip_down_stages,self.config.onchip_pipeline),
                    (gathered,-2,out,-3,-3,-3,-3))
            else:
                _,qx,qgu,qd=self.forward_operands(False)
                out,qh=self.projections(qx,qgu,qd)
            if not self.slot_output:
                result=self.tensor((n,d),torch.float32,output=True)
                self.movement(out,result,'combine')
            if self.product:
                # Forward-owned exact tensors never pin temporary arenas.
                state=(*qh,*self.saved_gu)
                if self.save_output:state=(*state,out)
                for ref in state:
                    self.buffers[ref]=replace(self.buffers[ref],output=True)
                self.outputs.extend(state)
            return self
        if self.product and self.config.backward_panels is not None:
            if self.situ_product or self.reuse_situ:
                raise ValueError("Backward panels require ordinary SwiGLU experts")
            operands = ((-3,e,d,h,'transpose',False,False),(-2,e,2*h,d,'transpose',False,False))
            if self.gate_up_state:
                qdt,qgut = self.prepare(operands)
                pre = (-10,-11 if self.gate_up_state=='mxfp8' else -9)
            else:
                # Preserve the FP32 gate/up derivative when only the product was saved.
                qdt,qgut,x,qgu = self.prepare((*operands,(-1,1,n,d,'row',False,True),
                                              (-2,e,2*h,d,'row',True,False)))
                pre = (self.gather_packed(x,-1,False),qgu)
            return self.panel_backward(*self.config.backward_panels,qdt,qgut,self.saved_output_ref(),
                                       pre,(-8,-9),self.config.training_state)
        if self.gate_up_state:
            from ._moe_saved import gate_up_backward
            return gate_up_backward(self)
        if p.backward_preparation=='joint':return self.joint_backward()
        gathered,qx,qgu,qd=self.forward_operands(True)
        out,qh=self.projections(qx,qgu,qd)
        slot_dy=self.tensor((e*cs,d));dw_route=self.tensor((e,c),torch.float32,output=True)
        self.movement(-7,slot_dy,'slot_grad',out,dw_route)
        operands=((slot_dy,e,cs,d,'row',False,False),(-3,e,d,h,'transpose',False,False),
                  (slot_dy,e,cs,d,'transpose',False,False))
        if self.product and cs%32==0 and p.quant.quant_math=='fp32':
            qdy,qdt,qdyt=self.prepare(operands)
            qht=self.reblock_product(cs,h)
        else:
            hidden=self.tensor((e*cs,h))
            self.step('mxfp8_moe_buffers','compile_dequant_hidden',(e*cs,h),(qh[0],qh[1],hidden))
            qdy,qdt,qdyt,qht=self.prepare((*operands,(hidden,e,cs,h,'transpose',False,False)))
        dh=self.tensor((e*cs,h));ddown=self.tensor((e*d,h),output=True)
        self.gemm(qdy,qdt,dh,'down_dx',cs,h,(d+31)//32*32)
        self.gemm(qdyt,qht,ddown,'down_dw',d,h,(cs+31)//32*32)
        dp=self.tensor((e*cs,2*h))
        self.gemm(qx,qgu,dp,'recompute',cs,2*h,(d+31)//32*32,'derivative',dh)
        qp,qpt,qgut,qxt=self.prepare(((dp,e,cs,2*h,'row',False,False),
            (dp,e,cs,2*h,'transpose',False,False),(-2,e,2*h,d,'transpose',False,False),
            (gathered,e,cs,d,'transpose',False,False)))
        dxg=self.tensor((e*cs,d));dgu=self.tensor((e*2*h,d),output=True)
        self.gemm(qp,qgut,dxg,'gate_dx',cs,d,(2*h+31)//32*32)
        self.gemm(qpt,qxt,dgu,'gate_dw',2*h,d,(cs+31)//32*32)
        dx=self.tensor((n,d),output=True);self.movement(dxg,dx,'dx')
        self.outputs=[dx,dgu,ddown,dw_route]
        return self

    def legacy_linear(self,a,b,out,dimensions,config,a_orientation='row',b_orientation='row',scales=None):
        from .kernels.mxfp8 import MXFP8Problem
        self.step('mxfp8_moe_buffers','compile_grouped_linear',
                  (self.shape[2],MXFP8Problem(*dimensions),config,a_orientation,b_orientation,scales is not None),
                  (a,b,out,*((out if scales is None else scales),)*4))

    def legacy_projections(self,gathered):
        from .kernels.mxfp8 import MXFP8Problem
        n,d,e,c,k,h=self.shape
        width=(h+31)//32*32
        hidden=self.tensor((e*c,width),torch.float8_e4m3fn)
        scales=self.tensor((e*c,width//32),torch.uint8)
        self.step('mxfp8_moe','compile_grouped_glu',
                  (e,MXFP8Problem(c,2*h,d),self.config.gate_up),
                  (gathered,-2,hidden,scales,scales,scales,scales))
        out=self.tensor((e*c,d))
        self.legacy_linear(hidden,-3,out,(c,d,h),self.config.down,scales=scales)
        return out,hidden,scales

    def legacy(self):
        """Expose storage for the existing staged/on-chip numerical kernels."""
        from .kernels.mxfp8 import MXFP8Problem
        n,d,e,c,k,h=self.shape;config=self.config
        gathered=self.tensor((e*c,d));self.movement(-1,gathered,'gather')
        if self.phase=='forward':
            if config.family=='grouped_onchip':
                out=self.tensor((e*c,d))
                self.step('mxfp8_moe_onchip','compile_onchip_experts',
                          (e,MXFP8Problem(c,2*h,d),config.gate_up,config.down,d,
                           config.onchip_down_stages,config.onchip_pipeline),
                          (gathered,-2,out,-3,-3,-3,-3))
            else:out,_,_=self.legacy_projections(gathered)
            result=self.tensor((n,d),torch.float32,output=True)
            self.movement(out,result,'combine');return self
        out,qh,sf=self.legacy_projections(gathered)
        slot_dy=self.tensor((e*c,d));dw_route=self.tensor((e,c),torch.float32,output=True)
        self.movement(-7,slot_dy,'slot_grad',out,dw_route)
        hidden=self.tensor((e*c,h))
        self.step('mxfp8_moe_buffers','compile_dequant_hidden',(e*c,h),(qh,sf,hidden))
        dh=self.tensor((e*c,h));self.legacy_linear(slot_dy,-3,dh,(c,h,d),config.down_dx,b_orientation='transpose')
        ddown=self.tensor((e*d,h),output=True)
        self.legacy_linear(slot_dy,hidden,ddown,(d,h,c),config.down_dw,'transpose','transpose')
        dp=self.tensor((e*c,2*h))
        self.step('mxfp8_moe','compile_grouped_glu',
                  (e,MXFP8Problem(c,2*h,d),config.recompute,True),
                  (gathered,-2,dp,dh,dh,dh,dh))
        dxg=self.tensor((e*c,d));self.legacy_linear(dp,-2,dxg,(c,d,2*h),config.gate_dx,b_orientation='transpose')
        dgu=self.tensor((e*2*h,d),output=True)
        self.legacy_linear(dp,gathered,dgu,(2*h,d,c),config.gate_dw,'transpose','transpose')
        dx=self.tensor((n,d),output=True);self.movement(dxg,dx,'dx')
        self.outputs=[dx,dgu,ddown,dw_route];return self

    def panel_backward(self, rows, group, qdt, qgut, saved_out, pre, product, product_mode):
        """Process contiguous expert groups with group-sized derivative scratch."""
        n, d, e, c, _, h = self.shape
        p = self.config.prepared
        index = self.tensor((e * c, 1), torch.int32)
        dr = self.tensor((e, c), torch.float32, output=True)
        qdy, qdyt, qxt = self.pair(c, d), self.pair(d, c), self.pair(d, c)
        self.step("nvfp4_moe_backward", "compile_route_panels", (*self.shape[:5], rows),
                  (-1, -7, -4, -6, -5, index, saved_out, dr, *qdy, *qdyt, *qxt))
        # One group owns the transient derivative and three packed matrices.
        # Keep the whole input adjoint until its token reduction.
        dh = self.tensor((group * c, h))

        def pair(rows, cols):
            return (self.tensor((group * rows, cols), torch.float8_e4m3fn),
                    self.tensor((group * rows, cols // 32), torch.uint8))

        qp = pair(c, 2 * h)
        qpt = pair(2 * h, c)
        qht = (-15, -16) if product_mode == "packed" else pair(h, c)
        dxg = self.tensor((e * c, d))
        dgu = self.tensor((e * 2 * h, d), output=True)
        dd = self.tensor((e * d, h), output=True)
        self.step("nvfp4_moe_backward", "compile_backward_groups", (e, c, d, h, group, p, product_mode),
                  (qdy, qdt, qgut, qdyt, qxt, pre, product, dh, qp, qpt, qht, dxg, dgu, dd))
        dx = self.tensor((n, d), output=True)
        self.movement(dxg, dx, "dx")
        self.outputs = [dx, dgu, dd, dr]
        return self

    def joint_backward(self):
        from .kernels.mxfp8 import MXFP8Problem
        n,d,e,c,k,h=self.shape;p=self.config.prepared;cs=p.physical_capacity(c)
        # Keep the selected separate/joint policy independent from input reuse.
        qxt=None  # Indexed gate dW reads X directly.
        indexed=p.input_preparation=='indexed_transpose'
        gathered=self.tensor((e*cs,1),torch.int32) if indexed else self.tensor((e*cs,d))
        slot_dy=self.tensor((e*cs,d)) if p.dy_preparation=='materialized' else -1
        if p.input_preparation!='gather_bf16':
            if p.weight_preparation=='dual_orientation' and not self.save_output:
                global_x,qgu,qd,qdt,qgut=self.prepare_backward_weights()
            else:
                global_x,qgu,qd,qdt,qgut=self.prepare(((-1,1,n,d,'row',False,True),
                    (-2,e,2*h,d,'row',True,False),(-3,e,d,h,'row',False,False),
                    (-3,e,d,h,'transpose',False,False),(-2,e,2*h,d,'transpose',False,False)))
            qx=self.gather_packed(global_x,gathered,not indexed,indexed)
            operands=((slot_dy,e,cs,d,'row',False,False),(slot_dy,e,cs,d,'transpose',False,False))
            if p.dy_preparation=='materialized':self.movement(-7,slot_dy,'slot_dy')
            if indexed:
                if p.dy_preparation!='materialized':
                    qdy,qdyt=self.pair(cs,d),self.pair(d,cs)
                    args=(-7,gathered,-5,qdy[0],qdy[1],qdyt[0],qdyt[1])
                    module,symbol='mxfp8_moe_dy','compile_routed_dy_quant'
                    if p.dy_preparation=='fused_all':
                        qxt=self.pair(d,cs);args=(*args,-1,qxt[0],qxt[1])
                        module,symbol='mxfp8_moe_backward_quant','compile_routed_backward_quant'
                    bounded=()
                    if p.bounded_dy:
                        bounded=(self.recompute_alignment(),p.down_dw.tile_k,p.down_dx.tile_m)
                        args=(*args,self.active_capacity)
                    self.step(module,symbol,
                        (n,d,e,c,cs,p.quant,p.transpose_warp_tokens,p.transpose_warp_raster,p.quant_grid,*bounded),
                        args)
                else:qdy,qdyt=self.prepare(operands)
                if p.dy_preparation!='fused_all' and p.gate_dw_engine!='indexed':
                    qxt=self.pair(d,cs)
                    bounded=(p.gate_dw.tile_k,) if p.bounded_xt else ()
                    args=(-1,gathered,qxt[0],qxt[1])
                    if p.bounded_xt:args=(*args,self.active_capacity)
                    self.step('mxfp8_moe_warp_quant','compile_indexed_expert_transpose',
                        (n,d,e,cs,p.quant,p.transpose_warp_tokens,p.transpose_warp_raster,p.quant_grid,*bounded),
                        args)
            else:
                qdy,qdyt,qxt=self.prepare((*operands,(gathered,e,cs,d,'transpose',False,False)))
        else:
            self.movement(-1,gathered,'gather');self.movement(-7,slot_dy,'slot_dy')
            qx,qgu,qd,qdt,qdy,qdyt,qgut,qxt=self.prepare(((gathered,e,cs,d,'row',False,False),
                (-2,e,2*h,d,'row',True,False),(-3,e,d,h,'row',False,False),
                (-3,e,d,h,'transpose',False,False),(slot_dy,e,cs,d,'row',False,False),
                (slot_dy,e,cs,d,'transpose',False,False),(-2,e,2*h,d,'transpose',False,False),
                (gathered,e,cs,d,'transpose',False,False)))
        dh=self.tensor((e*cs,h));self.gemm(qdy,qdt,dh,'down_dx',cs,h,(d+31)//32*32)
        if self.product:
            qh=(-8,-9)
            qp,qpt=self.pair(cs,2*h),self.pair(2*h,cs)
            self.step('mxfp8_moe_buffers','compile_saved_derivative',
                (e,MXFP8Problem(cs,2*h,d),p.recompute,p.quant,p.joint_recompute_engine!='legacy'),
                (qx[0],qgu[0],qx[1],qgu[1],dh,(dh,*qp,*qpt)))
            qht=self.reblock_product(cs,h)
        else:
            qh,qht,qp,qpt=self.pair(cs,h),self.pair(h,cs),self.pair(cs,2*h),self.pair(2*h,cs)
        if not self.product and self.active_capacity is None:
            self.joint_recompute(dh,qx,qgu,qh,qht,qp,qpt,p,cs,e,d,h)
        elif self.active_capacity is not None:
            alignment=self.recompute_alignment()
            self.joint_recompute(dh,qx,qgu,qh,qht,qp,qpt,p,cs,e,d,h,self.active_capacity,alignment)
            # Quantizer and MXFP8 MMA reduction tiles have different
            # granularities. Scrub only the skipped slice that a final K tile
            # will read; every later K tile is omitted by both dW kernels.
            if any(alignment%x for x in (p.down_dw.tile_k,p.gate_dw.tile_k)):
                self.step('mxfp8_moe_active','compile_initialize_reduction_tail',
                    (e,cs,h,alignment,p.down_dw.tile_k,p.gate_dw.tile_k),
                    (self.active_capacity,*qht,*qpt))
        return self.finish_backward(qh,qd,qp,qpt,qht,qgut,qxt,qdyt,gathered,indexed)

    def saved_output_ref(self):
        # Last saved input, after the product and any gate/up planes.
        return -10-{'':0,'bf16':1,'mxfp8':2}[self.gate_up_state]

    def route_gradient(self,qh,qd,gathered,indexed):
        from .kernels.mxfp8 import MXFP8Problem
        n,d,e,c,k,h=self.shape;p=self.config.prepared;cs=p.physical_capacity(c)
        dw_route=self.tensor((e,c),torch.float32,output=True)
        if self.route_partials is not None:
            self.step('mxfp8_moe_route_epilogue','compile_route_gradient_reduce',
                (e,c,cs,d//32,self.config.movement_threads),(self.route_partials,dw_route))
        elif self.save_output:
            out=self.saved_output_ref()
            self.movement(-7,out,'route_grad',out,dw_route)
        elif p.route_gradient_epilogue=='fused':
            route_gemm=p.route_gradient_gemm or p.down
            columns=(d+route_gemm.tile_n-1)//route_gemm.tile_n
            partials=self.tensor((e*cs,columns),torch.float32)
            prefix=() if self.active_capacity is None else (self.active_capacity,)
            active=() if self.active_capacity is None else (True,)
            self.step('mxfp8_moe_route_epilogue','compile_expert_route_gradient',
                (n,e,c,k,MXFP8Problem(cs,d,h),route_gemm,indexed,
                 self.active_capacity is not None,p.route_gradient_loader),
                (qh[0],qd[0],qh[1],qd[1],partials,gathered if indexed else -4,-6,-7,*prefix))
            self.step('mxfp8_moe_route_epilogue','compile_route_gradient_reduce',
                (e,c,cs,columns,self.config.movement_threads,*active),(partials,dw_route,*prefix))
        else:
            out=self.tensor((e*cs,d));self.gemm(qh,qd,out,'down',cs,d,h)
            self.movement(-7,out,'route_grad',out,dw_route)
        return dw_route

    def finish_backward(self,qh,qd,qp,qpt,qht,qgut,qxt,qdyt,gathered,indexed,dw_route=None):
        from .kernels.mxfp8 import MXFP8Problem
        n,d,e,c,k,h=self.shape;p=self.config.prepared;cs=p.physical_capacity(c)
        if dw_route is None:
            dw_route=self.route_gradient(qh,qd,gathered,indexed)
        # Consume the large per-slot dX immediately, before either weight
        # gradient can displace it from L2. The logical output order is fixed.
        early_dx = (
            self.phase in ("nvfp4_backward_local", "nvfp4_backward_situ_local", "nvfp4_backward_striped")
            and (d, k, h) == (768, 4, 256) and c in (512, 1024)
        )
        ddown=self.tensor((e*d,h),output=True)
        if not early_dx:
            self.gemm(qdyt,qht,ddown,'down_dw',d,h,cs)
        dxg=self.tensor((e*cs,d));self.gemm(qp,qgut,dxg,'gate_dx',cs,d,2*h)
        if early_dx:
            dx=self.tensor((n,d),output=True)
            self.movement(dxg,dx,'dx')
            self.gemm(qdyt,qht,ddown,'down_dw',d,h,cs)
        dgu=self.tensor((e*2*h,d),output=True)
        if p.gate_dw_engine=='indexed':
            self.step('mxfp8_moe_indexed_dw','compile_indexed_gate_dw',
                (n,e,MXFP8Problem(2*h,d,cs),p.gate_dw,p.quant,
                 p.indexed_dw_token_lanes,p.indexed_dw_gather_pairs,p.indexed_dw_producer_warps),
                (qpt[0],qpt[1],-1,gathered,dgu))
        else:self.gemm(qpt,qxt,dgu,'gate_dw',2*h,d,cs)
        if self.slot_output:
            dx=dxg
            self.buffers[dx]=replace(self.buffers[dx],output=True)
        elif not early_dx:
            dx=self.tensor((n,d),output=True);self.movement(dxg,dx,'dx')
        self.outputs=[dx,dgu,ddown,dw_route];return self

    def joint_recompute(self,dh,qx,qgu,qh,qht,qp,qpt,p,cs,e,d,h,active_capacity=None,active_m_alignment=0):
        from .kernels.mxfp8 import MXFP8Problem
        # Same-dtype shape aliases are constructed by the wrapper, not launchers.
        qp_view=self.alias(qp[0],(e*2*cs,h));sp_view=self.alias(qp[1],(e*2*cs,h//32))
        aux=(dh,qh[0],qh[1],qht[0],qht[1],qp_view,sp_view,qpt[0],qpt[1])
        if active_capacity is not None:aux=(*aux,active_capacity)
        self.step('mxfp8_moe_buffers','compile_expert_joint_recompute',
            (e,MXFP8Problem(cs,2*h,(d+31)//32*32),p.recompute,p.quant,p.joint_recompute_engine,
             active_m_alignment,p.joint_recompute_gradient_warps),
            (qx[0],qgu[0],qx[1],qgu[1],dh,aux))

    def alias(self,reference,shape):
        if not hasattr(self,'aliases'):self.aliases={}
        ref=self.tensor(shape,self.buffers[reference].dtype)
        self.aliases[ref]=reference
        return ref


def references(value):
    if isinstance(value,int):yield value
    else:
        for child in value:yield from references(child)


@lru_cache(maxsize=128)
def plan(key):
    from .moe import _parse
    shape,config_key,phase=json.loads(key)
    builder_type=Builder
    if phase.startswith('nvfp4_'):
        from ._nvfp4_moe import NVBuilder
        builder_type=NVBuilder
    if phase.startswith('saved_'):
        from ._moe_saved import SavedBuilder
        builder_type=SavedBuilder
    builder=builder_type(tuple(shape),_parse(config_key),phase).build()
    aliases=getattr(builder,'aliases',{})
    last=[b.birth for b in builder.buffers]
    for index,(_,_,_,arguments) in enumerate(builder.steps):
        for ref in references(arguments):
            if ref>=0:
                while ref in aliases:ref=aliases[ref]
                last[ref]=max(last[ref],index)
    dtypes=[];sizes=[];active={};free={};locations=[]
    for i,b in enumerate(builder.buffers):
        if i in aliases:
            locations.append(locations[aliases[i]]);continue
        if b.output:
            locations.append((-1,0));continue
        if b.dtype not in dtypes:
            dtypes.append(b.dtype);sizes.append(0)
        group=dtypes.index(b.dtype);alignment=max(1,16//b.dtype.itemsize)
        remaining=[]
        for end,offset,count in active.get(group,[]):
            if end<b.birth:free.setdefault(group,[]).append((offset,count))
            else:remaining.append((end,offset,count))
        count=math.prod(b.shape);offset=None
        for j,(start,length) in enumerate(free.get(group,[])):
            aligned=(start+alignment-1)//alignment*alignment
            if aligned+count<=start+length:
                offset=aligned;free[group].pop(j)
                if start+length>aligned+count:free[group].append((aligned+count,start+length-aligned-count))
                break
        if offset is None:
            offset=(sizes[group]+alignment-1)//alignment*alignment;sizes[group]=offset+count
        remaining.append((last[i],offset,count));active[group]=remaining
        locations.append((group,offset))
    layout=tuple((b.shape,b.dtype,*loc) for b,loc in zip(builder.buffers,locations))
    return builder,tuple(dtypes),tuple(sizes),layout,tuple(builder.outputs)


@lru_cache(maxsize=128)
@torch.compiler.assume_constant_result
def layout(shape,config_key,phase):
    key=json.dumps((shape,config_key,phase),sort_keys=True)
    _,dtypes,sizes,views,outputs=plan(key)
    return key,dtypes,sizes,views,outputs


def allocate(x,dtypes,sizes,views):
    arenas=[torch.empty(size,device=x.device,dtype=dtype) for size,dtype in zip(sizes,dtypes)]
    return [torch.empty(shape,device=x.device,dtype=dtype) if group<0 else
            arenas[group].narrow(0,offset,math.prod(shape)).view(shape)
            for shape,dtype,group,offset in views]


def compiled_plan(key,device):
    identity=key,device
    selected=_COMPILED.get(identity)
    if selected is not None:return selected
    with _COMPILE_LOCK:
        selected=_COMPILED.get(identity)
        if selected is None:
            selected=_compile_plan(key,device)
            _COMPILED[identity]=selected
        return selected


def _compile_plan(key,device):
    from .runtime import load_kernel_symbol
    builder,*_=plan(key)
    functions=[];lines=['def launch(inputs, buffers):']
    def expression(value):
        if isinstance(value,int):return f'inputs[{-value-1}]' if value<0 else f'buffers[{value}]'
        return '('+','.join(expression(v) for v in value)+',)'
    with torch.cuda.device(device):
        for module,symbol,parameters,arguments in builder.steps:
            functions.append(load_kernel_symbol(module,symbol)(*parameters))
            lines.append(f'    kernels[{len(functions)-1}]('+','.join(expression(v) for v in arguments)+')')
    namespace={'kernels':tuple(functions)}
    exec(compile('\n'.join(lines),'<rtx-moe-launch-plan>','exec'),namespace)
    launch=namespace['launch']
    launch.__rtx_resources__=tuple(functions)
    return launch


@torch.library.custom_op('rtx::moe_execute',mutates_args=('buffers',),device_types='cuda')
def execute(inputs:list[torch.Tensor],buffers:list[torch.Tensor],key:str)->None:
    compiled_plan(key,inputs[0].device.index)(inputs,buffers)


@execute.register_fake
def execute_fake(inputs,buffers,key):
    pass


class PreparedExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,gu,down,ids,weights,inverse,config_key):
        shape=(x.shape[0],x.shape[1],gu.shape[0],ids.shape[1],inverse.shape[1],down.shape[2])
        key,dtypes,sizes,views,outputs=layout(shape,config_key,'forward')
        buffers=allocate(x,dtypes,sizes,views)
        execute([x,gu.flatten(0,1),down.flatten(0,1),ids,weights,inverse],buffers,key)
        ctx.save_for_backward(x,gu,down,ids,weights,inverse)
        ctx.shape,ctx.config_key=shape,config_key
        return buffers[outputs[0]]

    @staticmethod
    def backward(ctx,dy):
        x,gu,down,ids,weights,inverse=ctx.saved_tensors
        key,dtypes,sizes,views,outputs=layout(ctx.shape,ctx.config_key,'backward')
        buffers=allocate(x,dtypes,sizes,views)
        execute([x,gu.flatten(0,1),down.flatten(0,1),ids,weights,inverse,dy.contiguous()],buffers,key)
        dx,dgu,ddown,dweights=[buffers[i] for i in outputs]
        return dx,dgu.view(gu.shape),ddown.view(down.shape),None,dweights,None,None


def prepared_experts(x,gu,down,ids,weights,inverse,config_key):
    return PreparedExperts.apply(x,gu,down,ids,weights,inverse,config_key)


def run_phase(x,gu,down,ids,weights,inverse,config,dy=None):
    """The same execution/memory objective used by offline autotuning."""
    from .moe import _config_key
    shape=(x.shape[0],x.shape[1],gu.shape[0],ids.shape[1],inverse.shape[1],down.shape[2])
    key,dtypes,sizes,views,outputs=layout(shape,_config_key(config),'forward' if dy is None else 'backward')
    buffers=allocate(x,dtypes,sizes,views)
    inputs=[x,gu.flatten(0,1),down.flatten(0,1),ids,weights,inverse]
    if dy is not None:inputs.append(dy.contiguous())
    with torch.no_grad():execute(inputs,buffers,key)
    if dy is None:return buffers[outputs[0]]
    dx,dgu,ddown,dweights=[buffers[i] for i in outputs]
    return dx,dgu.view(gu.shape),ddown.view(down.shape),dweights
