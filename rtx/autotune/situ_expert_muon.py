"""Isolated tuning identity for prepared E32 graphs with expert-only Muon."""

from .situ_prepared import PreparedSchedule, PreparedWorkload


class ExpertMuonWorkload(PreparedWorkload):
    """Full five-iteration Muon on independent H128 matrices, AdamW elsewhere."""

    def candidates(self):
        if (
            self.optimizer,
            self.width,
            self.experts,
            self.depth,
            self.hidden,
            self.top_k,
        ) != ("expert_muon", 512, 32, 1, 128, 4) or self.tokens not in (4096, 8192):
            raise ValueError("Expected an E32 D512 H128 top-four expert Muon layer")
        return tuple(
            PreparedSchedule(writer, backward)
            for backward in ("restore", "direct_max", "gate")
            for writer in ("per_bank", "grouped")
        )
