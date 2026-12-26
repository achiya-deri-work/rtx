"""Model definitions and individual workers for the matched SiTU byte LM study."""

import argparse
import hashlib
import importlib.util
import json
from dataclasses import asdict, dataclass
from pathlib import Path

SEEDS = (711, 712, 713)
ARMS = ("bf16", "mx", "fixed")
OPTIMIZERS = ("adamw", "muon")
STEPS = 600
HOLDOUT = 16
SOURCE_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Model:
    d: int
    depth: int
    heads: int
    batch: int
    intermediate: int
    experts: int = 0
    hidden: int = 0
    shared: int = 0
    seq: int = 512

    @property
    def tokens(self):
        return self.seq * self.batch

    @property
    def bank(self):
        if self.experts:
            return {"count": self.experts, "hidden": self.hidden, "shared": self.shared}
        return {}

    def __post_init__(self):
        if (
            self.d % self.heads
            or self.d // self.heads not in (64, 128)
            or self.d % 256
            or self.tokens % 128
            or self.intermediate % 128
            or self.depth < 1
            or bool(self.experts) != bool(self.hidden)
            or bool(self.experts) != bool(self.shared)
        ):
            raise ValueError("Expected aligned decoder dimensions")
        if self.experts and (
            self.tokens * 4 % (128 * self.experts)
            or self.hidden not in (128, 256)
            or self.shared % 128
        ):
            raise ValueError("Expected full 128-row expert tiles")


MODELS = {
    "dense32": Model(768, 6, 12, 16, 1280),
    "dense1024": Model(1024, 8, 8, 16, 2560),
    "moe82": Model(768, 6, 12, 16, 1280, 32, 128, 768),
    "moe307": Model(768, 8, 12, 15, 1280, 60, 256, 256),
    "moe1b": Model(1024, 12, 8, 25, 2560, 100, 256, 256),
}


def recipe_id():
    """Pin the sources that define the training recipe across independent workers."""
    h = hashlib.sha256()
    for module in (
        "eden_matrix",
        "train_dense_situ",
        "train_eden_projection",
        "eden_sparse",
        "compare_situ_mx",
        "tune_eden_projection",
    ):
        path = Path(importlib.util.find_spec("benchmarks." + module).origin)
        h.update(path.read_bytes())
    for name in (
        "models/decoder",
        "experimental_eden_projection",
        "experimental_mxfp8_glu",
        "experimental_situ_eden",
        "experimental_situ_moe",
        "routing",
        "kernels/situ_eden",
        "kernels/situ_eden_peaks",
        "kernels/situ_eden_adjoint",
        "kernels/situ_scatter",
    ):
        h.update((SOURCE_ROOT / "rtx" / (name + ".py")).read_bytes())
    return h.hexdigest()


def path(root, name, opt, arm, seed):
    return root / name / opt / f"{arm}-{seed}.json"


def parameters(root, name, opt, arm, *, steps=STEPS, probe=False):
    spec = MODELS[name]
    return argparse.Namespace(
        output=root / name / opt,
        architecture=name,
        model_spec=asdict(spec),
        recipe_id=recipe_id(),
        projections=arm,
        mlp_precision=None,
        stack=True,
        sparse=bool(spec.experts),
        bank=spec.bank,
        expert_width=spec.d,
        depth=1 if probe else spec.depth,
        intermediate=spec.intermediate,
        head_dim=spec.d // spec.heads,
        batch=spec.batch,
        seq=spec.seq,
        muon=opt == "muon",
        grad_clip=1.0,
        sink=False,
        no_qk=False,
        prenorm="rms",
        compact_o=False,
        mode="bf16",
        plans=None,
        expert_plan=None,
        experts=False,
        steps=steps,
    )


def make_ids(args, tokens, probe):
    import numpy as np
    import torch

    size = args.batch * (args.seq + 1)
    if probe:
        return torch.randint(
            0,
            256,
            (args.steps + 1, args.batch, args.seq + 1),
            generator=torch.Generator().manual_seed(451),
        ).cuda()
    data = np.load(tokens, mmap_mode="r")
    if data.ndim != 1 or len(data) < (args.steps + HOLDOUT) * size:
        raise ValueError("Train and held-out byte windows must be disjoint")
    raw = np.concatenate([data[: args.steps * size], data[-HOLDOUT * size :]])
    return torch.as_tensor(raw.astype(np.int64), device="cuda").view(
        -1, args.batch, args.seq + 1
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("opt", choices=OPTIMIZERS)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS)
    )
    parser.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Two synthetic steps through one layer in a separate directory",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Two real full-depth steps in a separate directory",
    )
    a = parser.parse_args()
    if a.probe and a.smoke:
        parser.error("Select a single diagnostic")
    import torch

    from .train_eden_projection import run

    root = (
        a.root / ("synthetic" if a.probe else "smoke") if a.probe or a.smoke else a.root
    )
    args = parameters(
        root,
        a.name,
        a.opt,
        a.arm,
        steps=2 if a.probe or a.smoke else STEPS,
        probe=a.probe,
    )
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    ids = make_ids(args, a.tokens, a.probe)
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        p = path(root, a.name, a.opt, a.arm, seed)
        if p.exists():
            raise FileExistsError(p)
        run(args, seed, ids)
        r = json.loads(p.read_text())
        if r["records"][-1]["step"] != args.steps or r["recipe_id"] != args.recipe_id:
            raise ValueError("Incomplete study output")


if __name__ == "__main__":
    main()
