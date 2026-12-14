"""Optional GPU stage. Keep the upstream EgoGPT environment separate from Chroma."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from egomemory.official_egorag import REVISION, digest, write_json

PROMPT = ("Imagine you are the character in the video, describing from a first-person perspective "
          "what you saw, and everything that happened over time. Use I as the subject.")
CHECKPOINT = "lmms-lab/EgoGPT-7b-EgoIT-EgoLife"
WEIGHTS = "6103a335329cca604a1cacc72c88e52fb4f23738"


def decode(path, start, end):
    """Use real seconds, never HHMMSSFF as a sample offset. CFR GroundVQA sources."""
    if not 0 <= start < end <= start + 30.001:
        raise ValueError("Expected a positive interval of at most 30 seconds")
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps <= 0:
            raise ValueError(f"Cannot decode {path}")
        first, last = math.ceil(start*fps - 1e-6), math.ceil(end*fps - 1e-6)
        selected = sorted({math.ceil((start+i)*fps - 1e-6) for i in range(math.ceil(end-start))})
        selected = [i for i in selected if first <= i < last]
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        frames = []
        for i in range(first, selected[-1]+1):
            if not capture.grab():
                raise ValueError(f"Missing frame {i} in {path.name}")
            if i in selected:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError("Frame decoding failed")
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-ss", str(start),
           "-i", str(path), "-t", str(end-start), "-map", "0:a:0", "-ac", "1",
           "-ar", "16000", "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, timeout=90)
    missing = b"matches no streams" in proc.stderr.lower()
    if proc.returncode and not missing:
        raise RuntimeError(proc.stderr.decode(errors="replace")[:300])
    n = round((end-start)*16000)
    audio = np.zeros(n, dtype=np.float32) if missing else np.frombuffer(proc.stdout, dtype="<f4")[:n].copy()
    if not len(audio):
        raise RuntimeError("Existing audio stream produced no samples")
    return dict(processed_video=np.stack(frames), frame_idx=selected, timestamps=[i/fps for i in selected],
                audio=audio, sample_rate=16000, missing_audio=missing, start_time=start, end_time=end)


def load_model(root, checkpoint, whisper_path, port=12356):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("EgoGPT needs CUDA. Use --check-media to test decoding alone.")
    if subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Wrong upstream revision")
    sys.path[:0] = [str(root / "EgoGPT"), str(root / "EgoRAG")]
    from egorag.models import egogpt as upstream_model
    from egorag.models.egogpt import EgoGPT
    if not 1 <= port <= 65535:
        raise ValueError("Invalid local Gloo port")

    def local_setup(rank, world_size):
        torch.distributed.init_process_group("gloo", rank=rank, world_size=world_size,
                                             init_method=f"tcp://127.0.0.1:{port}")
    from egogpt.model.speech_encoder.speech_encoder import WhisperWrappedEncoder
    if not whisper_path.is_file():
        raise FileNotFoundError(f"Use --whisper-path for the official large-v3.pt: {whisper_path}")
    if checkpoint == CHECKPOINT:
        from huggingface_hub import snapshot_download
        checkpoint = snapshot_download(
            repo_id=checkpoint, revision=WEIGHTS,
            allow_patterns=["*.json", "merges.txt", "model-*.safetensors"],
        )
    initialize = WhisperWrappedEncoder.__init__

    def from_local_whisper(instance, config, *args, **kwargs):
        config.speech_encoder = str(whisper_path.resolve())
        initialize(instance, config, *args, **kwargs)

    class AlignedEgoGPT(EgoGPT):
        def process_video(self, video_path, video_start_time, start_time, end_time, fps=1):
            if video_start_time != 0 or fps != 1:
                raise ValueError("Only relative 1 FPS inputs are supported")
            self.media = decode(Path(video_path), start_time, end_time)
            return self.media

    with (patch.object(WhisperWrappedEncoder, "__init__", from_local_whisper),
          patch.object(upstream_model, "setup", local_setup)):
        return AlignedEgoGPT(pretrained=checkpoint)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--egolife", type=Path, required=True)
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=ROOT / "results/groundvqa/dev/paper_method_v3/memory/clip_memory.jsonl")
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--whisper-path", type=Path, default=Path.home()/".cache/whisper/large-v3.pt")
    p.add_argument("--output", type=Path, default=ROOT / ".official-cache/egogpt")
    p.add_argument("--check-media", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.output.resolve() == args.manifest.resolve().parent:
        p.error("Use a fresh output directory")
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf8").splitlines()]
    model = None if args.check_media else load_model(args.egolife.resolve(), args.checkpoint, args.whisper_path)
    outputs, sources = [], {}
    for row in rows[:args.limit]:
        path = args.videos / Path(row["video_path"].replace("\\", "/")).name
        if path not in sources:
            with path.open("rb") as stream:
                h = hashlib.sha256()
                for block in iter(lambda: stream.read(1 << 20), b""):
                    h.update(block)
                sources[path] = h.hexdigest()
        start, end = row["start_time"], row["end_time"]
        if args.check_media:
            media = decode(path, start, end)
            print(row["clip_id"], len(media["timestamps"]), len(media["audio"]), media["missing_audio"])
            continue
        key = digest([REVISION, WEIGHTS if args.checkpoint == CHECKPOINT else None,
                      sources[path], args.checkpoint, str(args.whisper_path),
                      args.whisper_path.stat().st_mtime_ns, PROMPT, row["clip_id"],
                      start, end, row.get("transcript", "")])
        cache = args.output / "parts" / (key + ".json")
        if not cache.exists():
            import torch
            started = time.perf_counter()
            with torch.inference_mode():
                text = model.inference_video(str(path), 0, start, end, PROMPT)
            if not text or not text.strip():
                raise RuntimeError("Empty EgoGPT caption")
            media = model.media
            record = {k: row[k] for k in ("clip_id", "video_id", "date", "hour", "start_time", "end_time")}
            record.update(visual_caption=text.strip(), transcript=row.get("transcript", ""),
                          video_path=path.name, caption_source=args.checkpoint,
                          representative_frame_timestamps=media["timestamps"],
                          evidence_frames=[dict(frame_id=f"f{i}", timestamp=t, video_path=path.name)
                                           for i, t in zip(media["frame_idx"], media["timestamps"])],
                          ingestion=dict(wall_s=time.perf_counter()-started,
                                         missing_audio=media["missing_audio"], source_hash=sources[path]))
            write_json(cache, record)
            del model.media, media
        outputs.append(json.loads(cache.read_text(encoding="utf8")))
        print(len(outputs), row["clip_id"], flush=True)
    if outputs:
        target = args.output / ("preview.jsonl" if args.limit else "clip_memory.jsonl")
        target.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in outputs), encoding="utf8")


if __name__ == "__main__":
    main()
