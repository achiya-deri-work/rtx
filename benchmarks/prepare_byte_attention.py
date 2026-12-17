"""Stream unique UTF-8 documents from a Parquet text column into packed byte IDs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def prepare(source, output, tokens):
    import pyarrow.parquet as pq

    if tokens < 1 or output.suffix != ".npy" or output.exists():
        raise ValueError("expected a positive token count and a new .npy path")
    seen = set()
    temp = output.with_suffix(".npy.tmp")
    data = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint16, shape=(tokens,))
    end = 0
    for batch in pq.ParquetFile(source).iter_batches(batch_size=1024, columns=["text"]):
        chunk = bytearray()
        for text in batch.column(0).to_pylist():
            doc = text.encode("utf-8")
            # Bound the number of packed segments even for short documents.
            if len(doc) < 384:
                continue
            key = hashlib.sha256(doc).digest()
            if key in seen:
                continue
            seen.add(key)
            chunk.extend(doc)
            chunk.append(255)  # Never occurs in valid UTF-8.
            if len(chunk) >= tokens - end:
                break
        ids = np.frombuffer(chunk, dtype=np.uint8, count=min(len(chunk), tokens - end)).astype(np.uint16)
        ids[ids == 255] = 256
        data[end:end + len(ids)] = ids
        end += len(ids)
        if end == tokens:
            break
    del data
    if end != tokens:
        raise ValueError(f"only {end} tokens in source")
    temp.rename(output)
    return dict(documents=len(seen), tokens=end, min_bytes=384)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=2_000_000_000)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.tokens)))
