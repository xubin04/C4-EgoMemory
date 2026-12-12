from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import imageio_ffmpeg
from openai import OpenAI


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.clip_index import load_clip_manifest


def srt_clock(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe each native 30-second clip and write video-relative SRT files."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="FunAudioLLM/SenseVoiceSmall")
    parser.add_argument("--provider", default="siliconflow", choices=("siliconflow",))
    args = parser.parse_args()

    api_key = os.environ.get("SILICONFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("Missing SILICONFLOW_API_KEY")
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.siliconflow.cn/v1",
        timeout=90.0,
        max_retries=2,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    clips = load_clip_manifest(args.manifest)
    by_video: dict[tuple[str, str], list] = {}
    for clip in clips:
        by_video.setdefault((clip.video_id, clip.video_path), []).append(clip)

    metrics = {
        "clips": len(clips),
        "ok": 0,
        "no_audio": 0,
        "errors": 0,
        "cache_hits": 0,
        "model": args.model,
    }
    for (_, video_path), video_clips in by_video.items():
        video_clips.sort(key=lambda item: item.start_time)
        cues = []
        for clip in video_clips:
            cache_key = hashlib.sha256(
                f"{args.model}|{clip.video_path}|{clip.start_time}|{clip.end_time}".encode()
            ).hexdigest()[:24]
            cache_path = cache_dir / f"{clip.clip_id}_{cache_key}.json"
            value = None
            if cache_path.exists():
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    if cached.get("status") in {"ok", "no_audio"}:
                        value = cached
                        metrics["cache_hits"] += 1
                except (OSError, json.JSONDecodeError, UnicodeError):
                    value = None
            if value is None:
                started = time.perf_counter()
                try:
                    with tempfile.TemporaryDirectory(prefix="egomemory_asr_") as temporary:
                        wav_path = Path(temporary) / f"{clip.clip_id}.wav"
                        conversion = subprocess.run(
                            [
                                ffmpeg,
                                "-nostdin",
                                "-loglevel",
                                "error",
                                "-ss",
                                f"{clip.start_time:.3f}",
                                "-t",
                                f"{clip.end_time - clip.start_time:.3f}",
                                "-i",
                                clip.video_path,
                                "-vn",
                                "-ac",
                                "1",
                                "-ar",
                                "16000",
                                "-c:a",
                                "pcm_s16le",
                                str(wav_path),
                            ],
                            check=False,
                            capture_output=True,
                        )
                        if conversion.returncode != 0:
                            stderr = conversion.stderr.decode("utf-8", errors="replace")
                            if "Output file does not contain any stream" in stderr:
                                value = {
                                    "clip_id": clip.clip_id,
                                    "status": "no_audio",
                                    "text": "",
                                    "latency_ms": round((time.perf_counter() - started) * 1000),
                                }
                            else:
                                raise RuntimeError(stderr[-1200:])
                        if value is not None:
                            response = None
                        else:
                            with wav_path.open("rb") as handle:
                                response = client.audio.transcriptions.create(
                                    model=args.model, file=handle
                                )
                    if response is not None:
                        text = str(response.text or "").strip()
                        text = text.encode("utf-8", errors="replace").decode("utf-8")
                        value = {
                            "clip_id": clip.clip_id,
                            "status": "ok",
                            "text": text,
                            "latency_ms": round((time.perf_counter() - started) * 1000),
                        }
                except Exception as error:
                    value = {
                        "clip_id": clip.clip_id,
                        "status": "error",
                        "text": "",
                        "error": f"{type(error).__name__}: {error}",
                        "latency_ms": round((time.perf_counter() - started) * 1000),
                    }
                cache_path.write_text(
                    json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            if value.get("status") == "ok":
                metrics["ok"] += 1
                text = str(value.get("text") or "").strip()
                if text:
                    cues.append((clip.start_time, clip.end_time, text))
            elif value.get("status") == "no_audio":
                metrics["no_audio"] += 1
            else:
                metrics["errors"] += 1

        output_path = args.output_dir / f"{Path(video_path).stem}.srt"
        blocks = [
            f"{index}\n{srt_clock(start)} --> {srt_clock(end)}\n{text}"
            for index, (start, end, text) in enumerate(cues, start=1)
        ]
        output_path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")

    (args.output_dir / "transcription_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
