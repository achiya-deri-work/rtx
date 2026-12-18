"""Prepare the fast.ai Imagenette 320px archive without extracting arbitrary paths."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image, ImageOps


def decode(item):
    path, data = item
    with Image.open(io.BytesIO(data)) as im:
        pixels = np.array(ImageOps.fit(im.convert("RGB"), (320, 320), method=Image.Resampling.BILINEAR))
    return path, hashlib.sha256(pixels).hexdigest(), pixels


def prepare(archive, root):
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c":
        raise ValueError("Expected imagenette2-320.tgz")
    root.mkdir(parents=True, exist_ok=False)
    records = []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            path = Path(member.name)
            if member.isfile() and path.suffix.lower() == ".jpeg" and not path.name.startswith("."):
                records.append((path, tar.extractfile(member).read()))
    records.sort()
    classes = sorted({p.parent.name for p, _ in records})
    if len(classes) != 10:
        raise ValueError("Unexpected class set")
    images = np.lib.format.open_memmap(root / "pixels.npy", mode="w+", dtype=np.uint8,
                                       shape=(len(records), 320, 320, 3))
    splits = {"train": [], "val": []}
    pixel_hash = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(records), 256):
            for i, (path, sha, image) in enumerate(pool.map(decode, records[start:start+256]), start):
                images[i] = image
                splits[path.parts[1]].append((i, classes.index(path.parent.name), str(path), sha))
                pixel_hash.update(image)
    images.flush()
    # Retain the entire official validation set and remove any exact matches in train.
    held = {row[3] for row in splits["val"]}
    splits["train"] = [row for row in splits["train"] if row[3] not in held]
    manifest = dict(archive=digest, pixels=pixel_hash.hexdigest(), classes=classes, **splits)
    (root / "index.json").write_text(json.dumps(manifest))
    print(digest, manifest["pixels"], {k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.root)
