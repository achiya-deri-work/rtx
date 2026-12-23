"""Bounded joint moves over existing adapter axes. Adapters own all legality."""

from dataclasses import dataclass

from .core import Proposal


@dataclass(frozen=True)
class MutationGroup:
    name: str
    axes: tuple[str, ...]
    # Apply prerequisites first. A non-None domain restricts this axis only
    # inside the group. The underlying standalone axis remains available.
    domains: tuple[tuple, ...]


# Relative paths are instantiated per GEMM/leg. Never mix the stages of
# one GEMM with the scale or register schedule of another.
_RECIPES = (
    ("quant_pipeline", ("bf16_stages", "mxfp8_stages", "quantizer_warps")),
    ("k_pipeline", ("tile_k", "mxfp8_stages")),
    ("quant_load", ("quant_vec", "quant_load_bits")),
    ("store_pipeline", ("epilogue", "epilogue_stages")),
    ("persistence", ("persistent_waves", "grid_swizzle")),
    ("backward_streams", ("execution_order", "stream_schedule")),
    ("shared_gradient", ("shared_g_vector", "shared_g_launch")),
    (
        "scale_buffers",
        (
            ("scale_role", ("consumers",)),
            ("stages", (2, 3, 4)),
            ("scale_recycle", ("staged",)),
        ),
    ),
    ("tile_buffers", ("geometry", "stages")),
    ("mma_pipeline", ("stages", "mma_schedule")),
    ("prequant_tile", ("gemm_geometry", "gemm_stages")),
    ("prequant_pipeline", ("gemm_stages", "mma_schedule")),
    ("prequant_scales", ("scale_schedule", "scale_recycle")),
    ("scale_transport", ("scale_role", "scale_schedule")),
    ("recompute", ("pipeline", "glu_grad_load")),
    ("registers", ("producer_registers", "consumer_registers")),
    ("occupancy", ("gemm_registers", "gemm_stages")),
    ("tile_reuse", ("tiles_per_cta", "tile_locality")),
    ("persistent_tiles", ("gemm_persistence", "raster_group")),
    ("store", ("epilogue_transport", "stages")),
    ("split_reduction", ("dw_split_count", "dw_partition")),
    (
        "transpose",
        (
            ("transposed_load_engine", ("cp_async",)),
            "transposed_tile_rows",
            "transposed_tile_k",
        ),
    ),
    ("vector_io", ("vector", "warps")),
    ("glu_backward", ("backward_recompute", "backward_overlap")),
    ("saved_pack", (("saved_gate_quant", (True,)), "saved_vector_pack")),
    ("route_epilogue", ("route_gradient_epilogue", "route_gradient_loader")),
    (
        "sharded_columns",
        ("flat_column_shards_backward", "backward.column_groups", "backward.threads"),
    ),
    ("packed_columns", ("packed_column_shards_backward", "backward.column_groups")),
    ("quota", (("segmented_quotas", (True,)), "quota_threads", "quota_cache_items")),
    ("qb", ("qb_backend", "qb_threads")),
    ("metadata", (("metadata_backend", ("cute",)), "metadata_threads")),
    ("packed_sinkhorn", ("packed_sinkhorn_backend", "packed_persistent_threads")),
    ("column_ownership", ("column_groups", "threads")),
)


def mutation_groups(adapter):
    """Resolve declared dependencies against the axes exposed for this pass."""
    axes = getattr(adapter, "axes", {})
    if not callable(getattr(adapter, "update_fn", None)):
        return ()
    prefixes = {}
    for key in axes:
        parent, dot, leaf = key.rpartition(".")
        prefixes.setdefault(leaf, []).append(parent + dot)
    groups = []
    for label, fields in _RECIPES:
        specs = [(f, None) if isinstance(f, str) else f for f in fields]
        for prefix in prefixes.get(specs[0][0], ()):
            names = tuple(prefix + key for key, _ in specs)
            if not all(key in axes for key in names):
                continue
            domains = tuple(
                tuple(v for v in axes[key] if allowed is None or v in allowed)
                for key, (_, allowed) in zip(names, specs, strict=True)
            )
            if all(domains):
                groups.append(MutationGroup(prefix + label, names, domains))
    return tuple(groups)


def apply_group(adapter, config, edits):
    # Intermediate schedules may be illegal. Only evaluate the complete move.
    for axis, value in edits:
        config = adapter.update_fn(config, axis, value)
    return config


class GroupedMutationSearch:
    """Try coherent changes without requiring a better single-axis parent."""

    name = "grouped_mutation"

    def __init__(self, groups):
        self.groups = groups
        self.conditional = False

    def propose(self, adapter, history, rng, limit):
        parent = history.best
        if parent is None or limit <= 0:
            return []
        seen = history.seen_ids
        groups = list(self.groups)
        rng.shuffle(groups)
        if self.conditional:
            from ._conditional import rank, reverse
            from ._hierarchy import backend

            control = next(reverse(adapter, history, parent), None)
            if control is not None:
                return [control]
            from ._stable import parents

            parent = parents(history.successful)[0]
            rank(adapter, parent, groups, rng)
            family = adapter.context.family
            path = backend(family, parent.config)
        # Bound CPU work even for hundreds of nested expert coordinates.
        # The MoE wrapper requests 32 proposals just to filter families.
        proposals = []
        for i in range(32):
            group = groups[i % len(groups)]
            edits = tuple(
                (key, rng.choice(domain))
                for key, domain in zip(group.axes, group.domains, strict=True)
            )
            candidate = apply_group(adapter, parent.config, edits)
            if self.conditional and backend(family, candidate) != path:
                continue
            cid = adapter.config_id(candidate)
            if cid in seen or adapter.rejection(candidate) is not None:
                continue
            # Normalization can erase inactive axes or overwrite earlier
            # edits. Require at least two independent effective changes.
            ablations = {}
            for index, (key, _) in enumerate(edits):
                control = apply_group(
                    adapter, parent.config, edits[:index] + edits[index + 1 :]
                )
                control_id = adapter.config_id(control)
                if control_id != cid:
                    ablations[key] = (
                        control_id if adapter.rejection(control) is None else None
                    )
            if len(ablations) < 2:
                continue
            proposals.append(
                Proposal(
                    candidate,
                    self.name,
                    parent_config_id=parent.config_id,
                    coordinate=group.name,
                    coordinate_value=dict(edits),
                    metadata={
                        "group_axes": group.axes,
                        "without_axis": ablations,
                        "group_attempts": i + 1,
                    },
                )
            )
            seen.add(cid)
            if len(proposals) >= min(limit, 2):
                break
        return proposals

    def observe(self, observation):
        pass
