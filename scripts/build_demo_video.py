"""Build the narrated EgoMemory walkthrough. Requires Edge and online Edge TTS."""
import asyncio
import base64
import json
import math
import os
from pathlib import Path
import re
import subprocess as sp
from tempfile import TemporaryDirectory
import wave

import edge_tts
import imageio_ffmpeg
import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "deliverables/figures_src"
RESULTS = ROOT / "results/groundvqa/test"
ASSETS = ROOT / "docs/assets"
FF = imageio_ffmpeg.get_ffmpeg_exe()
HZ, FPS, LIMIT = 48000, 24, 12_000_000
LEAD, TAIL = round(.45 * HZ), round(.75 * HZ)
VOICES = ["en-US-AndrewMultilingualNeural", "en-US-BrianNeural"]

# Phrase boundaries are also the cue points for the stage. Joining preserves punctuation.
SCRIPT = [
    ("overview", "Overview", [
        "When a wearable assistant answers a question,",
        "it can only see video recorded before query time.",
        "Uniformly sampling sixty-four past frames",
        "misses brief moments.",
        "EgoMemory captions completed clips once",
        "and focuses only on matching evidence.",
    ]),
    ("retrieval", "Causal retrieval", [
        "Take this dough question at one hundred seventy-three seconds.",
        "Uniform sampling grabs noisy dough clips",
        "and guesses sugar.",
        "M3-Focus retrieves the sauce clip from earlier,",
        "pairs it with recent frames,",
        "locks all future frames after query time,",
        "and answers sauce—",
        "cutting tokens and latency in half.",
    ]),
    ("clarification", "Clarification", [
        "What if a question is ambiguous?",
        "On 'the kneaded dough',",
        "C2 asks a quick clarifying question",
        "when the clip holds two dough pieces,",
        "while skipping clear queries—",
        "cutting unnecessary follow-ups on Test-28",
        "from one hundred percent down to seven to fourteen percent.",
    ]),
    ("results", "Results", [
        "Across four models on Test-150,",
        "causal retrieval beats uniform sampling",
        "with two to five times fewer tokens",
        "and up to six point five times lower latency—",
        "even on the three-billion active Mixture-of-Experts model—",
        "paying back indexing cost",
        "after about nine to thirteen queries per clip.",
    ]),
    ("counting", "Counting limit", [
        "We also report one clear limit.",
        "On fast wire pickups—",
        "three picks in three seconds—",
        "M3-Focus finds the exact clip every time,",
        "yet the eight-billion model counts two wires instead of three.",
        "Across all counting questions,",
        "accuracy stays between thirty-three and fifty-three percent.",
    ]),
    ("links", "Links", [
        "Try the live workbench,",
        "or read our Poster, Report, and code on GitHub.",
    ]),
]


async def narrate(tmp):
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(key, None)

    async def speak(name, phrases, voice):
        text = " ".join(phrases).replace("— ", "—")
        tts = edge_tts.Communicate(text, voice, rate="+4%", boundary="WordBoundary")
        await tts.save(tmp / f"{name}.mp3", tmp / f"{name}.jsonl")

    # Use a single speaker throughout, even if a later scene fails.
    for voice in VOICES:
        print("Narrating:", voice, flush=True)
        statuses = await asyncio.gather(*(speak(k, lines, voice) for k, _, lines in SCRIPT),
                                        return_exceptions=True)
        errors = [e for e in statuses if isinstance(e, Exception)]
        if not errors:
            return voice
        print(errors[0], flush=True)
    raise errors[0]


def beats(metadata, phrases, start, end):
    """Align by characters so hyphenated words can span several TTS boundaries."""
    def letters(s):
        return re.sub("[^a-z0-9]", "", s.lower())

    offsets, transcript = [], ""
    for line in metadata.read_text("utf8").splitlines():
        word = json.loads(line)
        if word["type"] == "WordBoundary":
            token = letters(word["text"])
            transcript += token
            offsets.extend([word["offset"] / 1e7] * len(token))
    if transcript != letters("".join(phrases)):
        raise ValueError(f"Unexpected word boundaries for {metadata.name}: {transcript}")
    cues, pos = [], 0
    for phrase in phrases:
        cues.append(dict(text=phrase, start_sec=start + offsets[pos]))
        pos += len(letters(phrase))
    for i, cue in enumerate(cues):
        cue["end_sec"] = cues[i+1]["start_sec"] if i+1 < len(cues) else end
    return cues


def timeline(tmp):
    chunks, scenes, samples = [], [], 0
    for name, label, phrases in SCRIPT:
        raw = sp.check_output([FF, "-v", "error", "-i", tmp / f"{name}.mp3",
                               "-f", "s16le", "-ac", "2", "-ar", str(HZ), "pipe:1"])
        pcm = np.frombuffer(raw, "<i2").reshape(-1, 2)
        start = samples
        samples += LEAD + len(pcm) + TAIL
        chunks.append(np.pad(pcm, ((LEAD, TAIL), (0, 0))))
        cues = beats(tmp / f"{name}.jsonl", phrases, (start+LEAD)/HZ, (samples-TAIL)/HZ)
        scenes.append(dict(id=name, label=label, start_sec=start/HZ, end_sec=samples/HZ,
                           text=" ".join(phrases).replace("— ", "—"), beats=cues))
    return scenes, np.concatenate(chunks).astype(np.float32)


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, HZ, 0, "NONE", "not compressed"))
        f.writeframes(np.rint(pcm * 32767).astype("<i2").tobytes())


def pad(samples):
    # Close voicings with common tones; crossfade for 1.6 seconds.
    chords = [(48, 55, 60, 64), (45, 56, 61, 64), (41, 53, 57, 60, 64), (50, 53, 57, 60)]
    bed = np.zeros((samples, 2), np.float32)
    for i, start in enumerate(range(0, samples, 6*HZ)):
        block = bed[start:start+int(7.6*HZ)]
        t = np.arange(len(block)) / HZ
        env = np.sin(np.clip((7.6-t)/1.6, 0, 1)*np.pi/2)**2
        if i:
            env *= np.sin(np.clip(t/1.6, 0, 1)*np.pi/2)**2
        for j, note in enumerate(chords[i % 4]):
            phase = t * (2*np.pi * 440 * 2**((note-69)/12))
            # Truncated triangle series blended into the fundamental.
            wavelet = np.sin(phase) - .35*np.sin(3*phase)/9 + .14*np.sin(5*phase)/25
            pan = .32 * (-1)**j
            block += (env * wavelet)[:, None] * [1-pan, 1+pan]
    t = np.arange(samples) / HZ
    bed *= np.clip(np.minimum(t/1.5, (samples/HZ-t)/2.5), 0, 1)[:, None]
    return bed / np.abs(bed).max()


def mix(tmp, scenes, pcm):
    peak = 10**(-2.5/20)
    pcm *= peak / np.abs(pcm).max()
    write_wav(tmp / "narration.wav", pcm)
    # Smooth 10 ms activity blocks and interpolate gain at the sample rate.
    step = HZ // 100
    blocks = np.pad(pcm[:, 0], (0, -len(pcm) % step)).reshape(-1, step)
    active = np.abs(blocks).max(axis=1) > .018
    activity = np.convolve(active, np.hanning(41)/20, "same")
    duck = np.interp(np.arange(len(pcm)), np.arange(len(active))*step, 10**(-3*activity/20))
    pcm += pad(len(pcm)) * (duck * peak * 10**(-29/20))[:, None]
    t = np.arange(HZ) / HZ
    tick = (np.sin(2*np.pi*659.25*t) + .28*np.sin(2*np.pi*988*t))
    tick *= np.minimum(t/.012, 1) * np.exp(-t/.18) * np.minimum((1-t)/.05, 1)
    for scene in scenes:
        index = round(scene["start_sec"] * HZ)
        pcm[index:index+HZ] += tick[:, None] * (peak * 10**(-24/20) / np.abs(tick).max())
    # Avoid losing the last video frame to -shortest on fractional durations.
    extra = -len(pcm) % (HZ // FPS)
    write_wav(tmp / "final_audio.wav", np.pad(pcm, ((0, extra), (0, 0))))


def stage(tmp, scenes):
    data = json.loads((RESULTS / "analysis_summary.json").read_text("utf8"))
    with (RESULTS / "8b/rq1/predictions.jsonl").open(encoding="utf8") as f:
        q4 = {r["method"]: {k: r[k] for k in ("frames_used", "total_tokens", "total_ms")}
              for r in map(json.loads, f)
              if r["question_id"] == "e4cf448f-e442-4e19-bf87-1eee8fbf59d8_q04"}
    html = Path(__file__).with_name("demo_stage.html").read_text("utf8")

    def embed(match):
        name = match[1]
        path = (ROOT / "deliverables/poster/figures/qr_demo.png" if name == "qr_demo"
                else SRC / "keyframes" / (name + ".jpg"))
        mime = "png" if path.suffix == ".png" else "jpeg"
        return f"data:image/{mime};base64," + base64.b64encode(path.read_bytes()).decode()

    html = re.sub(r"asset:([\w]+)", embed, html)
    path = tmp / "demo_stage.html"
    payload = json.dumps(dict(scenes=scenes, data=data, q4=q4)).replace("</", r"<\/")
    path.write_text(html.replace("/*PAYLOAD*/", payload), "utf8")
    return path.as_uri()


def capture(tmp, url, frames):
    output = tmp / "master.mp4"
    args = [FF, "-v", "error", "-f", "image2pipe", "-vcodec", "mjpeg", "-r", str(FPS),
            "-i", "pipe:0", "-i", tmp / "final_audio.wav", "-map", "0:v", "-map", "1:a",
            "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
            "-colorspace", "bt709", "-color_range", "tv",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-ar", str(HZ), "-ac", "2",
            "-movflags", "+faststart", "-shortest", output]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True,
                                     args=["--disable-gpu", "--disable-skia-runtime-opts"])
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.goto(url)
        page.evaluate("() => Promise.all([...document.images].map(i => i.decode()))")
        render = "t => window.renderAt(t)"
        page.evaluate(render, 2.6)
        page.screenshot(path=tmp / "poster.jpg", type="jpeg", quality=98)
        with sp.Popen(args, stdin=sp.PIPE) as encoder:
            for n in range(frames):
                page.evaluate(render, n/FPS)
                encoder.stdin.write(page.screenshot(type="jpeg", quality=92))
                if n % 240 == 0:
                    print(f"Rendered {n}/{frames}", flush=True)
        browser.close()
        if encoder.returncode:
            raise RuntimeError("Video encoding failed")
    return output


def compress(tmp, master, duration):
    # Fall back to a duration-derived two-pass budget for long narrations.
    result = master
    options = [("-crf", "23")]
    for fraction in (.94, .84):
        kbps = int(LIMIT*8*fraction/duration/1000 - 160)
        options.append(("-b:v", f"{kbps}k"))
    for opt in options:
        print(result.name, result.stat().st_size, flush=True)
        if result.stat().st_size < LIMIT:
            break
        result = tmp / f"encode-{opt[1]}.mp4"
        args = [FF, "-v", "error", "-i", master, "-c:v", "libx264", "-preset", "medium",
                "-pix_fmt", "yuv420p", *opt]
        if opt[0] == "-b:v":
            args.extend(["-passlogfile", tmp / "budget"])
            sp.run([*args, "-pass", "1", "-an", "-f", "null", "-"], check=True)
            args.extend(["-pass", "2"])
        sp.run([*args, "-c:a", "copy", "-movflags", "+faststart", result], check=True)
    if result.stat().st_size >= LIMIT:
        raise ValueError("Video exceeds byte budget")
    return result


def verify(path, frames, samples):
    # Decode both streams, checking actual lengths even without a standalone ffprobe.
    probe = sp.run([FF, "-hide_banner", "-i", path, "-map", "0:v", "-f", "null", "-",
                    "-map", "0:a", "-f", "s16le", "pipe:1"], capture_output=True, check=True)
    info = probe.stderr.decode(errors="replace")
    streams = info.split("Stream mapping:")[0]
    print(streams, flush=True)
    if not (re.search(r"Video: h264.*yuv420p.*1920x1080.*24 fps", streams)
            and re.search(r"Audio: aac.*48000 Hz, stereo", streams)
            and int(re.findall(r"frame=\s*(\d+)", info)[-1]) == frames
            and abs(len(probe.stdout)//4 - samples) < HZ/FPS
            and np.any(np.frombuffer(probe.stdout, "<i2"))):
        raise ValueError("Stream verification failed")


def main():
    with TemporaryDirectory(dir=ROOT) as folder:
        tmp = Path(folder)
        voice = asyncio.run(narrate(tmp))
        scenes, pcm = timeline(tmp)
        duration = len(pcm)/HZ
        chapters = [dict(id=s["id"], title=s["label"], start_sec=round(s["start_sec"]),
                         exact_start_sec=s["start_sec"]) for s in scenes]
        print(voice, duration, json.dumps(chapters), flush=True)
        mix(tmp, scenes, pcm)
        frames = math.ceil(len(pcm)*FPS/HZ)
        master = capture(tmp, stage(tmp, scenes), frames)
        movie = compress(tmp, master, duration)
        verify(movie, frames, frames * (HZ // FPS))
        movie.replace(ASSETS / "egomemory_demo.mp4")
        (tmp / "poster.jpg").replace(ASSETS / "egomemory_demo_poster.jpg")
        manifest = json.dumps(chapters, indent=2)
        (SRC / "video_chapters.json").write_text(manifest + "\n", "utf8")
        print(manifest)


if __name__ == "__main__":
    main()
