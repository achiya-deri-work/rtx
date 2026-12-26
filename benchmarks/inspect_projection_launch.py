"""Inspect device-visible D512 graph dependencies and launch properties."""

import argparse
import json
from pathlib import Path

import torch
from cuda.bindings import driver as cu

from rtx.fp4 import _packed_fp4_view

from . import probe_projection_launch as study
from .probe_projection_handoff import _pack_pair_fake, launch
from .report_projection_turns import name


def checked(result):
    status, *values = result
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(status)
    return values


def inspect_node(node):
    (params,) = checked(cu.cuGraphKernelNodeGetParams(node))
    (attr,) = checked(
        cu.cuGraphKernelNodeGetAttribute(
            node, cu.CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION
        )
    )
    dim = attr.clusterDim

    def value(key):
        field = getattr(cu.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + key)
        return checked(cu.cuFuncGetAttribute(field, params.func))[0]

    return {
        "cluster": [dim.x, dim.y, dim.z],
        "required": [
            value("REQUIRED_CLUSTER_" + s) for s in ("WIDTH", "HEIGHT", "DEPTH")
        ],
        "grid": params.gridDimX,
        "block": params.blockDimX,
        "smem": params.sharedMemBytes,
        "registers": value("NUM_REGS"),
        "local": value("LOCAL_SIZE_BYTES"),
        "carveout": value("PREFERRED_SHARED_MEMORY_CARVEOUT"),
    }


def run():
    torch.manual_seed(1219)
    x = torch.randn(4096, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn_like(x[:512]).mul_(0.02)
    qx, sx, qw, sw, f = _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)
    y = torch.empty_like(x)
    args = (
        _packed_fp4_view(qx),
        _packed_fp4_view(qw),
        sx.view(-1, 4, 1024),
        sw.view(-1, 4, 1024),
        y,
        f,
    )
    rows = {}
    for spec in study.plans():
        op, fn = study.build(spec)
        launch(op, 4096, 512, x, w, f, qx, sx, qw, sw)
        fn(*args)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            launch(op, 4096, 512, x, w, f, qx, sx, qw, sw)
            fn(*args)
        raw = cu.CUgraph(graph.raw_cuda_graph())
        _, count = checked(cu.cuGraphGetNodes(raw))
        assert count == 2
        parents, children, edges, n = checked(cu.cuGraphGetEdges(raw, 2))
        assert n == 1
        row = {
            "pack": inspect_node(parents[0]),
            "gemm": inspect_node(children[0]),
            "edge": [int(edges[0].type), edges[0].from_port, edges[0].to_port],
        }
        print(spec, row, flush=True)
        rows[name(spec)] = row
        graph.instantiate()
        for scale in (0.0, 1.0, 0.001):
            x.normal_(std=scale)
            w.normal_(std=0.02)
            launch(study.FrontPack(512, True), 4096, 512, x, w, f, qx, sx, qw, sw)
            study.lane.gemm(2)(*args)
            ref = [t.clone() for t in (qx, sx, qw, sw, f, y)]
            for t in (qx, sx, qw, sw, f, y):
                t.view(torch.uint8).fill_(125)
            graph.replay()
            assert all(
                torch.equal(t.view(torch.uint8), u.view(torch.uint8))
                for t, u in zip((qx, sx, qw, sw, f, y), ref, strict=True)
            )
    return {
        "rows": rows,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "source": study.sources(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run()
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
