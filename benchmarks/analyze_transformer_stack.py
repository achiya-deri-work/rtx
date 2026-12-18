"""Reduce Nsight Systems SQLite exports from profile_transformer_stack to kernel timelines."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3


def family(name):
    if name == "_reblock":
        return "mlp_quant"
    if name.startswith("kernel_cutlass"):
        for marker, label in (("Derivative", "gate_derivative"), ("DequantizeHidden", "hidden_decode"),
                              ("GLUKernel", "gate_forward"), ("LinearFwdKernel", "mlp_mm"),
                              ("QuantKernel", "mlp_quant"), ("GemmKernel", "mlp_mm")):
            if marker in name:
                return label
    if name in ("Kernel2", "splitKreduce_kernel") or "gemm" in name.lower():
        return "projection_mm"
    if name in ("_produce", "pack_square_pv_value", "_pair", "_finish") or "fused_sum" in name:
        return "qkv_format"
    if name in ("packed_forward", "packed_backward", "_projection_dgrad", "reduce_kv"):
        return name
    if "layer_norm" in name or name == "reduce_kernel" or "fused_add" in name:
        return "residual_norm"
    return "other"


def timeline(db, start, end):
    query = """SELECT k.start, k.end, k.streamId, s.value, k.registersPerThread,
                      k.gridX, k.gridY, k.gridZ
               FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
               WHERE k.start >= ? AND k.end <= ? ORDER BY k.start"""
    rows = db.execute(query, (start, end)).fetchall()
    if not rows:
        raise ValueError("No kernels. Capture graph nodes and synchronize before ending each range.")
    origin = rows[0][0]
    stop = origin
    busy = 0
    totals = Counter()
    events = []
    for a, b, stream, name, regs, *grid in rows:
        busy += max(0, b - max(a, stop))
        stop = max(stop, b)
        label = family(name)
        totals[label] += b-a
        events.append([a-origin, b-a, stream, label, name.split("_object_at_")[0], regs, grid])
    apis = dict(db.execute("""SELECT s.value, count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                               JOIN StringIds s ON r.nameId=s.id
                               WHERE r.start >= ? AND r.end <= ? GROUP BY s.value""", (start, end)))
    return dict(kernel_count=len(rows), range_ns=end-start, span_ns=stop-origin, busy_ns=busy,
                gap_ns=stop-origin-busy, overlap_ns=sum(totals.values())-busy, kernel_ns=totals,
                runtime_calls=apis, fields=["start_ns", "duration_ns", "stream", "family",
                                            "kernel", "registers_per_thread", "grid"], events=events)


def analyze(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT text,start,end FROM NVTX_EVENTS WHERE text IN ('compiled','graph')").fetchall()
        if sorted(x[0] for x in rows) != ["compiled", "graph"]:
            raise ValueError(f"{path} requires exactly one compiled and one graph range")
        return {label: timeline(db, a, b) for label, a, b in rows}
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({p.stem: analyze(p) for p in args.files}, separators=(",", ":")))
