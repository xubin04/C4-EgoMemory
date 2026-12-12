"""CPU/GPU batch text indexing for the public Chinese Jake captions."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from egomemory.egolifeqa import load_clips, prepare, read_public
from egomemory.jake_retrieval import text_columns
from egomemory.official_egorag import digest, write_json

BGE = "BAAI/bge-small-zh-v1.5"
PIN = "7999e1d3359715c523056ef9478215996d62a620"


def encode(texts, device, batch, offline):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    opts = {"revision": PIN, "local_files_only": offline}
    tokenizer = AutoTokenizer.from_pretrained(BGE, **opts)
    model = AutoModel.from_pretrained(BGE, **opts).eval().to(device)
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    indexes = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            ids = indexes[i : i + batch]
            inputs = tokenizer(
                [texts[j] for j in ids],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            feature = model(**inputs).last_hidden_state[:, 0]
            out[ids] = torch.nn.functional.normalize(feature, dim=1).cpu().numpy()
            if i % (batch * 30) == 0:
                print(i, "/", len(texts), flush=True)
    return out


def encode_openclip(texts, device, batch, offline):
    import os

    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    import open_clip
    import torch

    torch.set_num_threads(4)
    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    features = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            tokens = tokenizer(texts[i : i + batch]).to(device)
            features.append(model.encode_text(tokens, normalize=True).cpu().numpy())
    return np.concatenate(features)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / ".official-cache/jake")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--encoder", choices=["bge", "openclip"], default="bge")
    p.add_argument("--kind", choices=["both", "visual", "audio"], default="both")
    p.add_argument(
        "--prepared",
        action="store_true",
        help="Index existing public.jsonl and clips.jsonl",
    )
    args = p.parse_args()
    start = time.perf_counter()
    if (args.root / "caption_config.json").exists() and not args.prepared:
        p.error("Use --prepared to avoid replacing EgoGPT captions")
    audit = {} if args.prepared else prepare(args.root)
    clips = load_clips(args.root)
    public = read_public(args.root / "public.jsonl")
    _, strings = text_columns(clips, public, args.kind, args.encoder)
    unique = list(dict.fromkeys(strings))
    encoder = encode_openclip if args.encoder == "openclip" else encode
    features = encoder(unique, args.device, args.batch, args.offline)
    lookup = {s: i for i, s in enumerate(unique)}
    vectors = features[[lookup[s] for s in strings]]
    vectors[[not s for s in strings]] = 0
    dest = args.root / ("index_" + args.kind + ".npy")
    np.save(dest, vectors, allow_pickle=False)
    label, pin = (
        (BGE, PIN)
        if args.encoder == "bge"
        else ("openclip", "ViT-B-32/laion2b_s34b_b79k")
    )
    meta = {
        "encoder": label,
        "revision": pin,
        "kind": args.kind,
        "n": len(clips),
        "queries": len(public),
        "device": args.device,
        "seconds": round(time.perf_counter() - start, 2),
        "fingerprint": digest(strings),
        "ids": digest([c["id"] for c in clips]),
        "vector_bytes": dest.stat().st_size,
        "audit": audit,
    }
    write_json(dest.with_suffix(".json"), meta)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
