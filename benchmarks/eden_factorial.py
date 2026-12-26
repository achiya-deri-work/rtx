"""Complete the paired 2x2 precision design at the original 3,000-step recipe."""

import argparse
import hashlib
import json
from pathlib import Path

from .eden_duration import ARMS, MODELS, STEPS, fingerprint
from .eden_matrix import OPTIMIZERS, SEEDS, make_ids, parameters, path, recipe_id
from .run_eden_matrix import checked, margins, match

RECIPE = "c5b75a70a5bda527deaaf62f633d61e74235de33e5a11ff4ddd08ae098e95e25"
DURATION = "db70a33540540a4e29dc12ee35df3028d6b22bb3d3417413805d39d7a602a91c"
CROSSES = {"projection": ("fixed", "mx"), "situ": ("mx", "fixed")}


def driver():
    return hashlib.sha256(Path(__file__).read_bytes() + RECIPE.encode()).hexdigest()


def controls(base, model, opt):
    records = {}
    for arm in ARMS:
        rows = []
        for seed in SEEDS:
            item = json.loads(path(base, model, opt, arm, seed).read_text())
            checked(item, model, opt, arm, seed, RECIPE, steps=STEPS)
            if item["duration_driver"] != DURATION:
                raise ValueError("Unexpected control driver")
            rows.append(item)
        records[arm] = rows
    match(records["mx"] + records["fixed"])
    threshold = json.loads((base / model / opt / "margins.json").read_text())
    if margins(records["mx"]) != threshold:
        raise ValueError("Expected frozen margins")
    return records, threshold


def validate(item, model, opt, case, seed, reference):
    proj, mlp = CROSSES[case]
    checked(item, model, opt, proj, seed, RECIPE, steps=STEPS, mlp_arm=mlp)
    if item["cross_driver"] != driver() or item["cross"] != case:
        raise ValueError("Mixed intervention")
    match([*reference, item])
    if item["optim_recipe"] != reference[0]["optim_recipe"]:
        raise ValueError("Mixed optimizer settings")
    return item


def run(base, root, model, opt, tokens):
    import torch

    from .train_dense_situ import digest
    from .train_eden_projection import run as train

    if recipe_id() != RECIPE or fingerprint() != DURATION:
        raise ValueError("Use the pre-store source copy for matched training")
    arms, _ = controls(base, model, opt)
    reference = arms["mx"] + arms["fixed"]
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    ids = make_ids(parameters(root, model, opt, "mx", steps=STEPS), tokens, False)
    if digest([ids]) != reference[0]["tokens_hash"]:
        raise ValueError("Training or evaluation data changed")
    identity = driver()
    # Alternate which precision switch runs first for each seed.
    for i, seed in enumerate(SEEDS):
        for case in tuple(CROSSES)[:: -1 if i % 2 else 1]:
            proj, mlp = CROSSES[case]
            dest = path(root / case, model, opt, proj, seed)
            args = parameters(root / case, model, opt, proj, steps=STEPS)
            args.mlp_precision = mlp
            args.output.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                print("START", model, opt, case, seed, flush=True)
                if identity != driver() or recipe_id() != RECIPE:
                    raise ValueError("Training sources changed")
                train(args, seed, ids)
                item = json.loads(dest.read_text())
                item.update(cross=case, cross_driver=identity)
                validate(item, model, opt, case, seed, reference)
                tmp = dest.with_suffix(".verified")
                tmp.write_text(json.dumps(item, indent=1, allow_nan=False) + "\n")
                tmp.replace(dest)
            item = json.loads(dest.read_text())
            validate(item, model, opt, case, seed, reference)
            print(
                "VERIFIED",
                model,
                opt,
                case,
                seed,
                item["records"][-1]["native"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("model", choices=MODELS)
    p.add_argument("opt", choices=OPTIMIZERS)
    p.add_argument("--tokens", type=Path, required=True)
    a = p.parse_args()
    run(a.base, a.root, a.model, a.opt, a.tokens)
