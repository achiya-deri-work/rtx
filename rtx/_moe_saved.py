"""Experimental saved-state routed experts. No change to inference or default training."""
from dataclasses import replace

import torch

from ._moe_execution import Builder, allocate, execute, layout


def product_rejection(config, shape):
    p=config.prepared
    if (config.family!='grouped_prepared' or p.forward_engine!='packed'
            or p.forward_row_layout!='original' or p.active_prefix or p.quant.scale_layout!='row_major'
            or shape[1]%32 or shape[5]%32 or p.quant.scale_rounding!='infinity'):
        return "Saved products require original static packed expert rows and block32 row-major MXFP8"
    if config.backward_panels is not None:
        n,d,e,c,k,h=shape
        rows,group=config.backward_panels
        if (k!=4 or n*k!=e*c or c%rows or e%group or d%128 or h%128 or p.physical_capacity(c)!=c
                or p.down_dw_splits!=1 or p.gate_dw_splits!=1 or p.down_dw_engine!='packed'
                or p.gate_dw_engine!='packed' or p.quant.quant_math!='fp32'
                or p.backward_preparation!='joint' or p.weight_preparation!='separate'
                or p.route_gradient_epilogue!='separate' or p.dy_preparation!='materialized'
                or p.input_preparation=='gather_bf16' or p.forward_glu_engine!='legacy'):
            return "Backward panels require full top-4, aligned expert groups and unsplit packed gradients"
    if config.gate_up_state and p.gate_up.mma_schedule=="pingpong":
        return "ping-pong GLU cannot save gate/up preactivations"
    if config.gate_up_state and p.physical_capacity(shape[3])//32>65535:
        return "Saved gate/up requires at most 65535 block32 groups per expert"
    if config.gate_up_state and (p.physical_capacity(shape[3])%32 or p.forward_glu_engine!='legacy'
                                 or p.quant.quant_math!='fp32'):
        return "Saved gate/up requires aligned capacity, legacy GLU and FP32 block quantization"
    if p.backward_preparation=='joint' and p.quant.quant_math!='fp32':
        return "Saved joint products require FP32 requantization"


def _phases(product, vendor):
    if product:
        return 'product_forward','product_backward'
    return 'saved_forward','saved_backward_blas' if vendor else 'saved_backward_mx'


class SavedBuilder(Builder):
    def build(self):
        n,d,e,c,k,h = self.shape
        p = self.config.prepared
        if (self.config.family != 'grouped_prepared' or p.forward_engine != 'packed'
                or p.forward_row_layout != 'original' or p.active_prefix
                or p.quant.scale_layout != 'row_major' or h % 32 or d % 32
                or p.physical_capacity(c) % 32 or p.gate_dw_engine == 'indexed'):
            raise ValueError("Saved routed experts require original, aligned row-major prepared operands")
        cs = p.physical_capacity(c)
        if self.phase == 'saved_forward':
            _,qx,qgu,qd = self.forward_operands(False)
            out,qh = self.projections(qx,qgu,qd)
            y = self.tensor((n,d),torch.float32,output=True)
            self.movement(out,y,'combine')
            # Keep only the actual typed tensors, never their scratch arenas.
            self.outputs = [y,out,*qh,*qx,*qgu]
            for ref in self.outputs:
                self.buffers[ref] = replace(self.buffers[ref],output=True)
            return self
        vendor = self.phase == 'saved_backward_blas'
        if not vendor and self.phase != 'saved_backward_mx':
            raise ValueError("Unknown saved-state phase")
        # Inputs 0..6 match ordinary backward; 7..13 are forward-owned state.
        out, qh, qx, qgu = -8,(-9,-10),(-11,-12),(-13,-14)
        gathered = self.tensor((e*cs,d)); self.movement(-1,gathered,'gather')
        slot_dy = self.tensor((e*cs,d))
        dr = self.tensor((e,c),torch.float32,output=True)
        self.movement(-7,slot_dy,'slot_grad',out,dr)
        hidden = self.tensor((e*cs,h))
        self.step('mxfp8_moe_buffers','compile_dequant_hidden',(e*cs,h),(*qh,hidden))
        operands = ((slot_dy,e,cs,d,'row',False,False),(-3,e,d,h,'transpose',False,False),
                    (-2,e,2*h,d,'transpose',False,False))
        if not vendor:
            operands += ((slot_dy,e,cs,d,'transpose',False,False),(hidden,e,cs,h,'transpose',False,False),
                         (gathered,e,cs,d,'transpose',False,False))
        qdy,qdt,qgut,*transposed = self.prepare(operands)
        dh = self.tensor((e*cs,h)); self.gemm(qdy,qdt,dh,'down_dx',cs,h,d)
        dp = self.tensor((e*cs,2*h)); self.gemm(qx,qgu,dp,'recompute',cs,2*h,d,'derivative',dh)
        operand = (dp,e,cs,2*h,'row',False,False)
        qp,*qpt = self.prepare((operand,) if vendor else (operand,(dp,e,cs,2*h,'transpose',False,False)))
        dxg = self.tensor((e*cs,d)); self.gemm(qp,qgut,dxg,'gate_dx',cs,d,2*h)
        dx = self.tensor((n,d),output=True); self.movement(dxg,dx,'dx')
        dgu = self.tensor((e*2*h,d),output=True); dd = self.tensor((e*d,h),output=True)
        if vendor:
            self.step('mxfp8_moe_buffers','compile_batched_bf16_dw',(e,2*h,d,cs),(dp,gathered,dgu))
            self.step('mxfp8_moe_buffers','compile_batched_bf16_dw',(e,d,h,cs),(slot_dy,hidden,dd))
        else:
            qdyt,qht,qxt = transposed
            self.gemm(qdyt,qht,dd,'down_dw',d,h,cs)
            self.gemm(qpt[0],qxt,dgu,'gate_dw',2*h,d,cs)
        self.outputs = [dx,dgu,dd,dr]
        return self


class SavedExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,gu,down,ids,weights,inverse,config_key,bf16_dw,situ=False):
        shape=(x.shape[0],x.shape[1],gu.shape[0],ids.shape[1],inverse.shape[1],down.shape[2])
        from .moe import _parse
        product = _parse(config_key).training_state in ('saved_product','gate_up_bf16','gate_up_mxfp8')
        phase,ctx.backward_phase=_phases(product,bf16_dw)
        if situ:
            if not product or bf16_dw:
                raise ValueError("SiTU requires saved product and MXFP8 gradients")
            phase,ctx.backward_phase="situ_product_forward","situ_product_backward"
        key,dtypes,sizes,views,outputs=layout(shape,config_key,phase)
        buffers=allocate(x,dtypes,sizes,views)
        execute([x,gu.flatten(0,1),down.flatten(0,1),ids,weights,inverse],buffers,key)
        ctx.save_for_backward(x,gu,down,ids,weights,inverse,*(buffers[i] for i in outputs[1:]))
        ctx.shape,ctx.config_key=shape,config_key
        return buffers[outputs[0]]

    @staticmethod
    def backward(ctx,dy):
        x,gu,down,ids,weights,inverse,*saved=ctx.saved_tensors
        phase=ctx.backward_phase
        key,dtypes,sizes,views,outputs=layout(ctx.shape,ctx.config_key,phase)
        buffers=allocate(x,dtypes,sizes,views)
        execute([x,gu.flatten(0,1),down.flatten(0,1),ids,weights,inverse,dy.contiguous(),*saved],buffers,key)
        dx,dgu,dd,dr=(buffers[i] for i in outputs)
        return (dx,dgu.view(gu.shape),dd.view(down.shape),None,dr,None,None,None,None)[:len(ctx.needs_input_grad)]


def saved_train_call(operands,dy,config):
    """Same saved operand handoff as bound training, including for graph timing."""
    from .moe import _config_key
    x,gu,down,ids,weights,inverse=operands
    shape=(x.shape[0],x.shape[1],gu.shape[0],ids.shape[1],inverse.shape[1],down.shape[2])
    inputs=[x,gu.flatten(0,1),down.flatten(0,1),ids,weights,inverse]
    cfg=_config_key(config)
    forward,phase=_phases(config.saves_product,config.training_state=='saved_bf16_dw')
    key,types,sizes,views,outputs=layout(shape,cfg,forward)
    buffers=allocate(x,types,sizes,views)
    execute(inputs,buffers,key)
    y,*saved=(buffers[i] for i in outputs)
    del buffers
    key,types,sizes,views,outputs=layout(shape,cfg,phase)
    buffers=allocate(x,types,sizes,views)
    execute([*inputs,dy.contiguous(),*saved],buffers,key)
    dx,dgu,dd,dr=(buffers[i] for i in outputs)
    return y,dx,dgu.view_as(gu),dd.view_as(down),dr


def gate_up_backward(builder):
    """No gate/up GEMM or rowwise X/weight packing for its replay."""
    n,d,e,c,k,h=builder.shape
    p=builder.config.prepared
    cs=p.physical_capacity(c)
    operands=((-3,e,d,h,'transpose',False,False),(-2,e,2*h,d,'transpose',False,False))
    if builder.reuse_situ:
        # Backward slots 1,2 carry transposed data. Scale inputs follow
        # the saved product, BF16 preactivations and BF16 expert output.
        if not builder.save_output or builder.gate_up_state!='bf16':
            raise ValueError("Reused SiTU requires BF16 gate/up and saved expert output")
        qdt,qgut,qd=(-2,-12),(-3,-13),None
    else:
        qdt,qgut,qd=builder.prepare((*operands,(-3,e,d,h,'row',False,False)))
    indexed=p.gate_dw_engine=='indexed'
    index=builder.tensor((e*cs,1),torch.int32)
    qdy,qdyt=builder.pair(cs,d),builder.pair(d,cs)
    qxt=qdyt if indexed else builder.pair(d,cs)
    extra=()
    if builder.config.fuse_saved_route:
        builder.route_partials=builder.tensor((e*cs,d//32),torch.float32)
        extra=(builder.saved_output_ref(),builder.route_partials)
    builder.step('mxfp8_moe_saved','compile_prepare',(n,d,e,c,k,cs,indexed,bool(extra)),
                 (-1,-7,-4,-6,-5,index,*qdy,*qdyt,*qxt,*extra))
    dh=builder.tensor((e*cs,h))
    builder.gemm(qdy,qdt,dh,'down_dx',cs,h,d)
    packed=builder.gate_up_state=='mxfp8'
    qh=(-8,-9)
    qp,qpt,qht=builder.pair(cs,2*h),builder.pair(2*h,cs),builder.pair(h,cs)
    builder.step('mxfp8_moe_saved','compile_derivative',(e,cs,h,packed,False,builder.situ_product),
                 (dh,-10,-11 if packed else -9,*qh,*qp,*qpt,*qht))
    return builder.finish_backward(qh,qd,qp,qpt,qht,qgut,qxt,qdyt,index,True)
