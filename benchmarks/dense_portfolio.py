"""Role-balanced MXFP8 training proposals for the experimental acquisition policy."""

from collections import Counter
from dataclasses import replace

from rtx.autotune._opening_moves import backward, forward
from rtx.autotune.core import Proposal
from rtx.configs.pingpong import pingpong_config

ROLES = (
    "gate_dx",
    "down_dw",
    "gate_forward",
    "gate_dw",
    "down_dx",
    "down_forward",
    "pipeline",
    "overlap",
    "geometry",
    "packing",
    "quantization",
    "registers",
)


def axis_moves(a, c, role, rng):
    if role == "overlap":
        yield "backward_overlap", replace(c, backward_overlap=not c.backward_overlap)
        for k in ("gate_backward", "down_backward"):
            b = getattr(c, k)
            stream = "single" if b.stream_schedule == "dual_stream" else "dual_stream"
            yield (
                k + ".stream_schedule",
                replace(c, **{k: replace(b, stream_schedule=stream)}),
            )
        return
    if role == "packing":
        axes = [
            "gradient_quantization_path",
            "hidden_quantization_path",
            "saved_vector_pack",
            "saved_gate_quant",
            "saved_reblock_warps",
        ]
    elif role == "quantization":
        axes = [
            "cooperative_quant.launch",
            "down_quant.launch",
            "recompute_quant.launch",
        ]
    else:
        if c.recompute_backend != "prequant":
            return
        names = {
            "pipeline": ("pipeline", "gemm_stages", "scale_recycle"),
            "geometry": ("gemm_geometry",),
            "registers": (
                "gemm_registers",
                "gemm_maxrregcount",
                "producer_registers",
                "consumer_registers",
            ),
        }
        axes = ["recompute_gemm." + n for n in names[role]]
    # Cycle through coordinates so a large domain cannot consume the shortlist.
    values = {}
    for axis in axes:
        if axis in a.axes:
            values[axis] = list(a.axes[axis])
            rng.shuffle(values[axis])
    while any(values.values()):
        for axis, domain in values.items():
            if not domain:
                continue
            value = domain.pop()
            try:
                candidate = a.update_fn(c, axis, value)
                if (
                    role == "pipeline"
                    and candidate.recompute.gemm.stages == c.recompute.gemm.stages
                ):
                    continue
                if (
                    role == "packing"
                    and axis
                    in ("gradient_quantization_path", "hidden_quantization_path")
                    and value != "separate"
                ):
                    # Materialization switches to row-major operands. Rebuild
                    # the full matching geometry for the paired CTA groups.
                    gate = candidate.gate_backward
                    if gate.dx.gemm.mma_schedule == "pingpong":
                        dx = replace(gate.dx, gemm=pingpong_config(layout="row_major"))
                        candidate = replace(
                            candidate, gate_backward=replace(gate, dx=dx)
                        )
                yield axis, candidate
            except (TypeError, ValueError, KeyError):
                continue


class DensePortfolio:
    """Round-robin measured roles. Retry unsupported moves with a new parent later."""

    def __init__(self):
        self.attempts = Counter()
        self.audit = []
        self.cursor = 0

    def propose(self, a, parents, history, rng):
        seen = set(history.seen_ids)
        donors = [o.config for o in parents]
        for _ in ROLES:
            role = ROLES[self.cursor % len(ROLES)]
            self.cursor += 1
            audit = {
                "role": role,
                "trial": len(history.current),
                "raw": 0,
                "rejected": 0,
                "duplicates": 0,
                "legal": 0,
            }
            self.audit.append(audit)
            proposals = []
            for parent in parents[:3]:
                c = parent.config
                if role.endswith("_forward"):
                    moves = forward(c, role, donors)
                elif role.endswith(("_dx", "_dw")):
                    moves = backward(c, role, donors, a.context.workload["m"])
                else:
                    moves = axis_moves(a, c, role, rng)
                for label, candidate in moves:
                    audit["raw"] += 1
                    if a.rejection(candidate):
                        audit["rejected"] += 1
                        continue
                    cid = a.config_id(candidate)
                    if cid in seen:
                        audit["duplicates"] += 1
                        continue
                    seen.add(cid)
                    audit["legal"] += 1
                    proposals.append(
                        Proposal(
                            candidate,
                            "grouped_mutation",
                            parent.config_id,
                            label,
                            None,
                            {"probe": role},
                        )
                    )
                    if len(proposals) >= 6:
                        break
                if proposals:
                    break
            if proposals:
                self.attempts[role] += 1
                return proposals
        return []


class CoverageScheduler:
    def __init__(self, inner, portfolio):
        self.inner = inner
        self.portfolio = portfolio

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def select(self, names, stats, trial):
        arm = "grouped_mutation"
        if (
            self.portfolio.cursor < len(ROLES)
            and arm in names
            and stats[arm].unavailable_until <= trial
        ):
            return arm
        return self.inner.select(names, stats, trial)
