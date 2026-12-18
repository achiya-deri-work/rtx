import pytest
import torch
from dataclasses import replace

from rtx._routing_varlen import _repair_targets


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width,k", [(7,1),(16,4),(16,16),(24,16),(32,4),(36,6),(64,33),(128,64),(128,127),(129,6),(256,33),(385,32),(512,256),(991,49),(1024,1024)])
def test_packed_topk_matches_aten_ties_masks_and_tail(width,k):
    from rtx._routing_varlen import _packed_row_topk
    n=4097
    gen=torch.Generator(device="cuda").manual_seed(201)
    x=torch.randint(-2,3,(n,width),device="cuda",generator=gen).float()
    x[::8].fill_(-torch.inf)
    x[1::8].zero_()
    x[1::8,1::2]=-0.
    x[2::8,::3]=-0.
    values=torch.empty((n,k),device=x.device)
    ids=torch.empty((n,k),device=x.device,dtype=torch.int64)
    args=(x.flatten(),values.flatten(),ids.flatten(),n,width,k)
    torch.library.opcheck(_packed_row_topk,args,test_utils=("test_schema","test_faketensor"))
    _packed_row_topk(*args)
    expected,indices=x.topk(k,dim=1)
    assert torch.equal(indices,ids) and torch.equal(expected.view(torch.int32),values.view(torch.int32))


def test_packed_repair_abi_and_search():
    from rtx.routing import RoutingKernelConfig
    from rtx.autotune.varlen_routing import make_adapter,packed_structural_seeds
    from rtx.autotune.routing import make_routing_adapter
    config=RoutingKernelConfig()
    assert 'packed_repair_backend' not in config.to_dict()
    assert RoutingKernelConfig.from_token(config.to_token()[:25])==config
    for mode in ('mixed','split','split_warp'):
        c=replace(config,packed_repair_backend=mode)
        assert RoutingKernelConfig.from_dict(c.to_dict())==RoutingKernelConfig.from_token(c.to_token())==c
    with pytest.raises(ValueError):RoutingKernelConfig.from_token(config.to_token()[:-1]+[-1])
    packed=make_adapter(21504,17,24,4,5,config,None)
    assert 'split_warp' in make_adapter(16384,16,16,4,5,config,None).axes['packed_repair_backend']
    small=make_adapter(256,3,8,4,5,config,None)
    flat=make_routing_adapter(21504,24,4,None)
    assert packed.axes['packed_repair_backend']==('mixed','split','split_warp')
    assert small.axes['packed_repair_backend']==packed.axes['packed_repair_backend']
    w=replace(config,packed_repair_backend='split_warp')
    s=replace(config,packed_repair_backend='split')
    assert len({packed.config_id(c) for c in (config,s,w)})==3
    assert flat.config_id(w)==flat.config_id(config) and small.config_id(w)!=small.config_id(s)
    assert any(c.packed_repair_backend=='split_warp' for c in packed_structural_seeds(config,repair_challenger='split_warp'))


@pytest.mark.parametrize('phase',[0,15,16,63])
def test_exact_phase_specialization_with_ties_and_empty_targets(phase):
    from torch.fx.experimental.proxy_tensor import make_fx
    rng=torch.Generator().manual_seed(98)
    values=torch.randint(0,3,(5,24),generator=rng).float()
    values[0]=-torch.inf
    pv,pt=values.topk(16,dim=1)
    pos=torch.tensor([0,2,31,57,2047])
    p=torch.tensor(phase)
    k=4
    hashed=(pos[:,None]*1103515245+pt*12345+pos[:,None]*pt*1013904223+
            p*(pt*2654435761+2246822519))%104729
    idx=hashed.float().masked_fill(~pv.isfinite(),-torch.inf).topk(k,dim=1).indices
    expected=(pt.gather(1,idx),pv.gather(1,idx)) if phase>=16 else (pt[:,:k],pv[:,:k])
    stage='early' if phase<16 else 'late'
    for mode in (stage,'mixed'):
        ids,scores=_repair_targets(pv,pt,pos,p,k,mode)
        assert torch.equal(ids,expected[0]) and torch.equal(scores,expected[1])
    graph=make_fx(lambda v,t:_repair_targets(v,t,pos,p,k,stage))(pv,pt)
    assert ('aten.topk.default' in graph.code)==(phase>=16)


def test_complete_packed_repair_domain():
    from rtx._routing_varlen import packed_warp_repair_supported
    from rtx.autotune.varlen_routing import make_adapter
    from rtx.routing import RoutingKernelConfig
    for e in range(1,129):
        for k in range(1,min(32,e)+1):
            assert packed_warp_repair_supported(16000,e,k)==(k<e)
    assert not packed_warp_repair_supported(2**24,128,32)
    assert not packed_warp_repair_supported(8,129,1)
    assert not packed_warp_repair_supported(8,64,33)
    config=RoutingKernelConfig()
    for n,b,e,k in [(1,1,2,1),(16384,64,36,6),(70001,16,128,32)]:
        for training in (False,True):
            adapter=make_adapter(n,b,e,k,5,config,None,training=training)
            assert 'split_warp' in adapter.axes['packed_repair_backend']
            assert adapter.rejection(replace(config,packed_repair_backend='split_warp')) is None
    assert 'packed_repair_backend' not in make_adapter(256,1,4,4,5,config,None).axes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_complete_warp_selection_domain():
    from rtx._routing_topk import _select_row
    gen=torch.Generator(device='cuda').manual_seed(23)
    for e in range(1,129):
        x=torch.randint(-2,3,(35,e),device='cuda',generator=gen).float()
        x[::8].fill_(-torch.inf)
        x[1::8].zero_()
        x[1::8,1::2]=-0.
        x[2::8,::3]=-0.
        x[3::8].normal_(generator=gen)
        for k in range(1,e+1):
            v,i=_select_row(x,k,True)
            a,b=x.topk(k,dim=1)
            assert torch.equal(i,b) and torch.equal(v.view(torch.int32),a.view(torch.int32)),(e,k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize('e,k',[(7,1),(36,6),(64,17),(128,32)])
def test_cuda_split_warp_exact_packed_route_and_score_gradient(e,k):
    from rtx._routing_varlen import routing
    from rtx.routing import RoutingKernelConfig
    gen=torch.Generator(device='cuda').manual_seed(105+e)
    cu=torch.tensor([0,0,63,194,257],device='cuda',dtype=torch.int32)
    x=torch.randn(257,e,device='cuda',generator=gen)
    x[::7]=0.
    x=torch.nn.functional.logsigmoid(x).requires_grad_()
    config=RoutingKernelConfig(qb_backend='native_warp',metadata_backend='cute',quota_threshold=0)
    def run(mode):
        return routing(x,cu,top_k=k,steps=5,qb=5,rounds=64,
                       config=replace(config,packed_repair_backend=mode))
    expected=run('mixed')
    result=run('split_warp')
    dy=torch.randn(expected.route_weights.shape,device='cuda',generator=gen)
    for a,b in zip(result,expected):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    dx,=torch.autograd.grad(result.route_weights,x,dy)
    ref,=torch.autograd.grad(expected.route_weights,x,dy)
    torch.testing.assert_close(dx,ref,rtol=0,atol=0)
    pv,pt=x.detach().topk(min(e,max(16,2*k)),dim=1)
    pv[::8]=-torch.inf
    pos=torch.arange(len(x),device='cuda')
    for phase,stage in [(15,'early'),(16,'late'),(63,'late')]:
        args=(pv,pt,pos,torch.tensor(phase,device='cuda'),k)
        torch.testing.assert_close(_repair_targets(*args,stage,True),_repair_targets(*args,'mixed'),rtol=0,atol=0)
