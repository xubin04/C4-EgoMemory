"""Build one embedding per distinct subtitle cue, retaining its original clip."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from index_egolifeqa import BGE, PIN, ROOT, encode

from egomemory.egolifeqa import load_clips
from egomemory.official_egorag import digest, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / ".official-cache/jake")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    start = time.perf_counter()
    clips = load_clips(args.root)
    seq = [cue["text"] for c in clips for cue in c["cues"]]
    unique = list(dict.fromkeys(seq))
    features = encode(unique, args.device, args.batch, args.offline)
    indices = {s: i for i, s in enumerate(unique)}
    matrix = features[[indices[s] for s in seq]]
    path = args.root / "cues.npy"
    np.save(path, matrix, allow_pickle=False)
    info = {
        "encoder": BGE,
        "revision": PIN,
        "device": args.device,
        "unique": len(unique),
        "cues": len(seq),
        "fingerprint": digest(seq),
        "seconds": round(time.perf_counter() - start, 2),
        "vector_bytes": path.stat().st_size,
    }
    write_json(path.with_suffix(".json"), info)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
