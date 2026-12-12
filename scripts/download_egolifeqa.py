"""Fetch only the public Jake annotations and source inventory, never videos or weights."""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

DATASET = "lmms-lab/EgoLife"
VERSION = "143fb319be7aa5ae210c936bf4f0f3a86092afb0"
EXPECTED = "2933e8d4c94d70d2b61319cc173c41b8dbb12deddd7cb0f24608a302d9b9ee33"
QA = "EgoLifeQA/EgoLifeQA_A1_JAKE.json"
BASE = Path(__file__).resolve().parents[1] / ".official-cache/jake"


def request(url):
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=(10, 45))
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument(
        "--prepare",
        action="store_true",
        help="Also build the blind public query file and SRT bank",
    )
    args = p.parse_args()
    data = request(
        f"https://huggingface.co/api/datasets/{DATASET}/revision/{VERSION}"
    ).json()
    if data["sha"] != VERSION:
        raise ValueError("Unexpected revision")
    paths = sorted(f["rfilename"] for f in data["siblings"])
    files = [QA] + [
        s
        for s in paths
        if re.fullmatch(
            r"EgoLifeCap/(DenseCaption|Transcript)/A1_JAKE/DAY[1-7]/A1_JAKE_DAY[1-7]_\d{8}\.srt",
            s,
        )
    ]
    videos = [
        s
        for s in paths
        if re.fullmatch(r"A1_JAKE/DAY[1-7]/DAY[1-7]_A1_JAKE_\d{8}\.mp4", s)
    ]
    if len(files) != 151 or len(videos) != 6266:
        raise ValueError(
            f"Incorrect inventory: {len(files)} inputs, {len(videos)} sources"
        )

    def fetch(name):
        path = args.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            payload = path.read_bytes()
        else:
            payload = request(
                f"https://huggingface.co/datasets/{DATASET}/resolve/{VERSION}/{name}"
            ).content
        if name == QA:
            if len(json.loads(payload)) != 500:
                raise ValueError("Wrong benchmark")
        elif b"-->" not in payload:
            raise ValueError(f"Invalid SRT {name}")
        temp = path.with_suffix(".part")
        temp.write_bytes(payload)
        temp.replace(path)
        return hashlib.sha256(payload).hexdigest()

    with ThreadPoolExecutor(6) as pool:
        hashes = dict(zip(files, pool.map(fetch, files)))
    manifest = {
        "dataset": DATASET,
        "version": VERSION,
        "videos": videos,
        "sha256": hashes,
    }
    if (
        hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        != EXPECTED
    ):
        raise ValueError(
            "Inventory changed. Inspect the revision or retry with a clean --root."
        )
    (args.root / "inventory.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf8"
    )
    print(
        f"Downloaded and hashed {len(files)} annotations for {len(videos)} video IDs."
    )
    if args.prepare:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from egomemory.egolifeqa import prepare

        if (args.root / "caption_config.json").exists():
            raise ValueError("Choose a separate root for the annotation bank")
        print(prepare(args.root))


if __name__ == "__main__":
    main()
