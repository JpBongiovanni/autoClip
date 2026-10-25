"""Cut vertical Shorts out of an OBS VOD.

Pipeline, unchanged by the UI:
  faster-whisper transcript
  -> Grok highlight pick, few-shot from the example Shorts folder
  -> ffmpeg 9:16 crop and burned captions

The function below is the only entry point a UI, routine, or Grok Bot skill
needs. It does not import Gradio.

    paths, metadata = generate_shorts(
        vod_path="./currentVod",
        examples_dir="./my best shorts",
        num_clips=6,
        crop_mode="scale",          # or "facecam"
        output_dir="shorts_out",
    )
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".ts", ".m4v", ".flv"}
CROP_MODES = ("scale", "facecam")
MIN_CLIPS = 3
MAX_CLIPS = 10
MIN_CLIP_SECONDS = 12
MAX_CLIP_SECONDS = 58
XAI_URL = "https://api.x.ai/v1/chat/completions"
DEFAULT_MODEL = "grok-4-1-fast-non-reasoning"


class PipelineError(RuntimeError):
    """Expected failure (missing key, no video, bad API reply)."""


def generate_shorts(
    vod_path: str | os.PathLike = "./currentVod",
    examples_dir: str | os.PathLike = "./my best shorts",
    num_clips: int = 6,
    crop_mode: str = "scale",
    output_dir: str | os.PathLike = "shorts_out",
    progress=None,
) -> tuple[list[str], dict]:
    """Run the full pipeline.

    Returns (mp4 paths, metadata). metadata["clips"] entries have title,
    description, hook, start, end, and timestamps.
    """
    clips_wanted = int(num_clips)
    if clips_wanted < MIN_CLIPS or clips_wanted > MAX_CLIPS:
        raise PipelineError(f"Number of clips must be between {MIN_CLIPS} and {MAX_CLIPS}.")
    if crop_mode not in CROP_MODES:
        raise PipelineError(f"Crop mode must be one of: {', '.join(CROP_MODES)}.")

    _step(progress, 0.01, "Checking inputs")
    api_key = _api_key()
    ffmpeg, ffprobe = _require_bins()
    vod = resolve_video(vod_path)
    examples = Path(examples_dir).expanduser()
    if not examples.is_dir():
        raise PipelineError(f"Examples folder not found: {examples}")
    out = Path(output_dir or "shorts_out").expanduser()
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="autoclip_") as tmp:
        work = Path(tmp)
        wav = work / "audio.wav"
        _step(progress, 0.05, "Extracting audio")
        _extract_audio(ffmpeg, vod, wav)
        duration = _duration(ffprobe, vod)
        _step(progress, 0.10, "Transcribing")
        segments = _transcribe(wav, duration, progress)
        if not segments:
            raise PipelineError("No speech detected in the VOD.")

        _step(progress, 0.62, "Reading example Shorts")
        examples_payload = _load_examples(ffmpeg, examples, work, progress)
        _step(progress, 0.70, "Asking Grok for highlights")
        chosen = _select_clips(
            api_key, segments, examples_payload, clips_wanted, duration, progress
        )

        paths: list[str] = []
        rendered: list[dict] = []
        width, height = _video_size(ffprobe, vod)
        for index, clip in enumerate(chosen, start=1):
            _step(
                progress,
                0.82 + 0.16 * ((index - 1) / max(len(chosen), 1)),
                f"Rendering {index}/{len(chosen)}",
            )
            filename = _slug(clip["title"], index)
            dest = out / filename
            _render_clip(
                ffmpeg,
                vod,
                clip,
                segments,
                dest,
                work,
                crop_mode,
                width,
                height,
            )
            record = {
                "file": str(dest.resolve()),
                "title": clip["title"],
                "description": clip["description"],
                "hook": clip["hook"],
                "start": round(clip["start"], 2),
                "end": round(clip["end"], 2),
                "timestamps": f"{_clock(clip['start'])}–{_clock(clip['end'])}",
            }
            paths.append(record["file"])
            rendered.append(record)

    metadata = {
        "vod": str(vod.resolve()),
        "crop_mode": crop_mode,
        "output_dir": str(out.resolve()),
        "clips": rendered,
    }
    (out / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    _step(progress, 1.0, f"Done. {len(paths)} shorts in {out}")
    return paths, metadata


def resolve_video(vod_path: str | os.PathLike) -> Path:
    """A video file, or the newest video inside a folder."""
    path = Path(vod_path).expanduser()
    if path.is_file():
        if path.suffix.lower() not in VIDEO_EXTS:
            raise PipelineError(f"Not a video file: {path}")
        return path
    if path.is_dir():
        videos = [
            item
            for item in path.iterdir()
            if item.is_file() and item.suffix.lower() in VIDEO_EXTS
        ]
        if not videos:
            raise PipelineError(f"No video found in {path}")
        videos.sort(key=lambda item: item.stat().st_mtime, reverse=True)
        return videos[0]
    raise PipelineError(f"VOD path not found: {path}")


def _step(progress, fraction: float, message: str) -> None:
    if progress is not None:
        progress(float(fraction), message)


def _api_key() -> str:
    key = os.environ.get("XAI_API_KEY", "").strip()
    if not key:
        raise PipelineError(
            "Missing API key. Set the XAI_API_KEY environment variable and run again."
        )
    return key


def _require_bins() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise PipelineError(
            "ffmpeg and ffprobe must be on PATH. Install ffmpeg, then reopen the terminal."
        )
    return ffmpeg, ffprobe


def _run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        tail = (exc.stderr or exc.stdout or "").strip().splitlines()
        detail = tail[-1] if tail else "ffmpeg failed"
        raise PipelineError(detail) from exc


def _extract_audio(ffmpeg: str, vod: Path, wav: Path) -> None:
    _run(
        [
            ffmpeg, "-y", "-i", str(vod),
            "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", str(wav),
        ]
    )


def _duration(ffprobe: str, vod: Path) -> float:
    result = _run(
        [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "csv=p=0", str(vod),
        ]
    )
    try:
        return max(0.0, float(result.stdout.strip()))
    except ValueError as exc:
        raise PipelineError(f"Could not read duration of {vod.name}") from exc


def _video_size(ffprobe: str, vod: Path) -> tuple[int, int]:
    result = _run(
        [
            ffprobe, "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=p=0:s=x", str(vod),
        ]
    )
    line = result.stdout.strip().splitlines()[0]
    width, height = line.split("x")
    return int(width), int(height)


def _transcribe(wav: Path, duration: float, progress) -> list[dict]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise PipelineError(
            "faster-whisper is not installed. Run: pip install -r requirements.txt"
        ) from exc

    model_name = os.environ.get("WHISPER_MODEL", "small")
    device = os.environ.get("WHISPER_DEVICE", "auto")
    if device == "auto":
        device = "cuda" if _cuda_available() else "cpu"
    compute = os.environ.get("WHISPER_COMPUTE_TYPE")
    if not compute:
        compute = "float16" if device == "cuda" else "int8"
    try:
        model = WhisperModel(model_name, device=device, compute_type=compute)
    except Exception as exc:
        if device != "cpu":
            model = WhisperModel(model_name, device="cpu", compute_type="int8")
        else:
            raise PipelineError(f"Could not load Whisper model '{model_name}': {exc}") from exc

    rows: list[dict] = []
    segments, _info = model.transcribe(
        str(wav),
        vad_filter=True,
        word_timestamps=False,
    )
    span = duration or 1.0
    for segment in segments:
        text = (segment.text or "").strip()
        if not text:
            continue
        rows.append({"start": float(segment.start), "end": float(segment.end), "text": text})
        frac = 0.10 + 0.50 * min(1.0, float(segment.end) / span)
        _step(progress, frac, f"Transcribing {_clock(segment.end)}")
    return rows


def _cuda_available() -> bool:
    try:
        import ctranslate2
    except ImportError:
        return False
    try:
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _load_examples(ffmpeg: str, folder: Path, work: Path, progress) -> list[dict]:
    """Few-shot material from ./my best shorts.

    A sibling .json (title, description, hook, optional transcript) is used
    as-is. Otherwise the short is transcribed once and cached.
    """
    videos = sorted(
        (
            item for item in folder.iterdir()
            if item.is_file() and item.suffix.lower() in VIDEO_EXTS
        ),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )[:4]
    json_only = [
        item for item in folder.glob("*.json")
        if item.name != ".examples_cache.json"
    ]
    cache_path = folder / ".examples_cache.json"
    cache = _read_json(cache_path) if cache_path.is_file() else {}
    if not isinstance(cache, dict):
        cache = {}

    payload: list[dict] = []
    for index, video in enumerate(videos, start=1):
        sidecar = video.with_suffix(".json")
        if sidecar.is_file():
            data = _read_json(sidecar)
            if isinstance(data, dict):
                payload.append(_example_from_mapping(data, video.stem))
                continue
        key = f"{video.name}:{video.stat().st_mtime_ns}:{video.stat().st_size}"
        cached = cache.get(key)
        if isinstance(cached, dict) and cached.get("transcript"):
            payload.append(cached)
            continue
        _step(progress, 0.63, f"Transcribing example {index}/{len(videos)}")
        sample = work / f"example_{index}.wav"
        _run(
            [
                ffmpeg, "-y", "-i", str(video), "-t", "90",
                "-vn", "-ac", "1", "-ar", "16000",
                "-c:a", "pcm_s16le", str(sample),
            ]
        )
        try:
            segments = _transcribe(sample, 90, progress=None)
        except PipelineError:
            segments = []
        text = " ".join(row["text"] for row in segments)[:1200]
        item = {
            "title": video.stem,
            "description": "",
            "hook": "",
            "transcript": text,
        }
        cache[key] = item
        payload.append(item)

    if not payload:
        for sidecar in json_only[:4]:
            data = _read_json(sidecar)
            if isinstance(data, dict):
                payload.append(_example_from_mapping(data, sidecar.stem))

    if cache:
        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return payload


def _example_from_mapping(data: dict, fallback_title: str) -> dict:
    return {
        "title": str(data.get("title") or fallback_title),
        "description": str(data.get("description") or ""),
        "hook": str(data.get("hook") or ""),
        "transcript": str(data.get("transcript") or "")[:1200],
    }


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _select_clips(api_key, segments, examples, num_clips, duration, progress) -> list[dict]:
    chunks = _split_segments(segments, max_chars=60000)
    if len(chunks) == 1:
        raw = _request_clips(api_key, chunks[0], examples, num_clips, duration)
        return _validate_clips(raw, duration, num_clips)

    pool: list[dict] = []
    for index, chunk in enumerate(chunks, start=1):
        _step(progress, 0.70 + 0.08 * (index / len(chunks)), f"Scanning part {index}/{len(chunks)}")
        per_chunk = max(2, min(4, num_clips))
        try:
            found = _request_clips(api_key, chunk, examples, per_chunk, duration)
        except PipelineError:
            continue
        start = chunk[0]["start"]
        end = chunk[-1]["end"]
        for clip in found:
            if start - 1 <= clip["start"] <= end + 1:
                pool.append(clip)
    if not pool:
        raise PipelineError("Grok did not return any highlights.")
    pool = pool[: num_clips * 3]
    _step(progress, 0.80, "Picking the final shorts")
    raw = _request_final(api_key, pool, segments, examples, num_clips, duration)
    return _validate_clips(raw, duration, num_clips)


def _split_segments(segments: list[dict], max_chars: int) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    current: list[dict] = []
    size = 0
    for segment in segments:
        line_len = len(segment["text"]) + 24
        if current and size + line_len > max_chars:
            chunks.append(current)
            current = []
            size = 0
        current.append(segment)
        size += line_len
    if current:
        chunks.append(current)
    return chunks


def _request_clips(api_key, segments, examples, num_clips, duration) -> list[dict]:
    transcript = _lines(segments)
    window = f"{_clock(segments[0]['start'])}–{_clock(segments[-1]['end'])}"
    user = (
        f"VOD length: {_clock(duration)} ({duration:.1f} seconds).\n"
        f"Transcript window: {window}. Only use timestamps inside this window.\n"
        f"Pick {num_clips} shorts.\n\n"
        f"Example shorts the creator already likes:\n{_format_examples(examples)}\n\n"
        f"Transcript:\n{transcript}"
    )
    return _call_for_clips(api_key, user)


def _request_final(api_key, pool, segments, examples, num_clips, duration) -> list[dict]:
    blocks = []
    for clip in pool:
        snippet = _lines(_window(segments, clip["start"], clip["end"]))
        blocks.append(
            f"- candidate {clip['start']:.1f}-{clip['end']:.1f} "
            f"title={clip.get('title', '')!r} hook={clip.get('hook', '')!r}\n{snippet}"
        )
    user = (
        f"VOD length: {duration:.1f} seconds. Choose the best {num_clips} "
        "non-overlapping shorts from these candidates. You may nudge the "
        "in and out points to the nearest sentence boundary.\n\n"
        f"Example shorts:\n{_format_examples(examples)}\n\n"
        f"Candidates:\n" + "\n\n".join(blocks)
    )
    return _call_for_clips(api_key, user)


def _call_for_clips(api_key: str, user: str) -> list[dict]:
    system = (
        "You select YouTube Shorts from a livestream transcript. "
        "Match the hook, pacing, and subject of the creator's examples. "
        "Each short needs a spoken hook in the opening seconds and a payoff. "
        "Length 20 to 58 seconds. Do not overlap. Do not invent lines or timestamps. "
        "Return JSON only, shaped as "
        '{"clips":[{"start":0,"end":0,"title":"","description":"","hook":""}]} '
        "where start and end are seconds from the beginning of the VOD. "
        "title is a Shorts title, hook is the opening line, "
        "description is one or two sentences."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    reply = _chat(api_key, messages)
    try:
        return _parse_clips(reply)
    except PipelineError:
        messages.append({"role": "assistant", "content": reply[:4000]})
        messages.append(
            {
                "role": "user",
                "content": "That was not valid JSON. Reply again with only the JSON object.",
            }
        )
        return _parse_clips(_chat(api_key, messages))


def _chat(api_key: str, messages: list[dict]) -> str:
    model = os.environ.get("GROK_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    body = {
        "model": model,
        "temperature": 0.2,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    try:
        return _post_chat(api_key, body)
    except PipelineError as exc:
        if "response_format" not in str(exc):
            raise
        body.pop("response_format", None)
        return _post_chat(api_key, body)


def _post_chat(api_key: str, body: dict) -> str:
    request = urllib.request.Request(
        XAI_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:600]
        raise PipelineError(f"Grok API error {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise PipelineError(f"Could not reach the Grok API: {exc.reason}") from exc
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise PipelineError("Grok API returned an unexpected response.") from exc
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    if not isinstance(content, str) or not content.strip():
        raise PipelineError("Grok API returned an empty highlight list.")
    return content


def _parse_clips(text: str) -> list[dict]:
    data = _loose_json(text)
    clips = data.get("clips") if isinstance(data, dict) else data
    if not isinstance(clips, list):
        raise PipelineError("Grok did not return a clips list.")
    parsed = []
    for item in clips:
        if not isinstance(item, dict):
            continue
        try:
            start = _parse_time(item.get("start"))
            end = _parse_time(item.get("end"))
        except (TypeError, ValueError):
            continue
        parsed.append(
            {
                "start": start,
                "end": end,
                "title": str(item.get("title") or "Short").strip() or "Short",
                "description": str(item.get("description") or "").strip(),
                "hook": str(item.get("hook") or "").strip(),
            }
        )
    if not parsed:
        raise PipelineError("Grok did not return any usable clips.")
    return parsed


def _loose_json(text: str) -> dict | list:
    stripped = text.strip()
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
    stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", stripped, re.DOTALL)
        if not match:
            raise PipelineError("Grok did not return JSON.")
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            raise PipelineError("Grok returned invalid JSON.") from exc


def _parse_time(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    parts = text.split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(text)
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


def _validate_clips(raw: list[dict], duration: float, num_clips: int) -> list[dict]:
    cleaned = []
    for clip in raw:
        start = max(0.0, float(clip["start"]))
        end = float(clip["end"])
        if duration:
            start = min(start, duration)
            end = min(end, duration)
        if end - start < MIN_CLIP_SECONDS:
            continue
        if end - start > MAX_CLIP_SECONDS:
            end = start + MAX_CLIP_SECONDS
        if duration and end > duration:
            end = duration
        if end - start < MIN_CLIP_SECONDS:
            continue
        cleaned.append({**clip, "start": start, "end": end})
    cleaned.sort(key=lambda clip: clip["start"])
    kept: list[dict] = []
    for clip in cleaned:
        if kept and clip["start"] < kept[-1]["end"] - 0.4:
            continue
        kept.append(clip)
        if len(kept) == num_clips:
            break
    if not kept:
        raise PipelineError("None of the suggested highlights fit a Short (12–58 seconds).")
    return kept


def _lines(segments: list[dict]) -> str:
    return "\n".join(
        f"{segment['start']:.1f}|{segment['end']:.1f}|{segment['text']}"
        for segment in segments
    )


def _window(segments: list[dict], start: float, end: float) -> list[dict]:
    return [
        segment
        for segment in segments
        if segment["end"] >= start - 0.3 and segment["start"] <= end + 0.3
    ]


def _format_examples(examples: list[dict]) -> str:
    if not examples:
        return "(none yet — pick strong standalone moments anyway)"
    blocks = []
    for example in examples:
        blocks.append(
            "\n".join(
                [
                    f"title: {example.get('title') or ''}",
                    f"hook: {example.get('hook') or ''}",
                    f"description: {example.get('description') or ''}",
                    f"transcript: {(example.get('transcript') or '')[:700]}",
                ]
            )
        )
    return "\n---\n".join(blocks)


def _render_clip(
    ffmpeg, vod, clip, segments, dest, work, crop_mode, width, height
) -> None:
    start = clip["start"]
    length = clip["end"] - clip["start"]
    ass_name = "captions.ass"
    ass_path = work / ass_name
    ass_path.write_text(_ass(segments, start, clip["end"]), encoding="utf-8")
    video_filter = _video_filter(
        ffmpeg, vod, clip, work, crop_mode, width, height, ass_name
    )
    cmd = [
        ffmpeg, "-y",
        "-ss", f"{start:.3f}",
        "-t", f"{length:.3f}",
        "-i", str(vod),
        "-filter_complex", video_filter,
        "-map", "[vout]",
        "-map", "0:a:0?",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "160k",
        "-movflags", "+faststart",
        "-shortest",
        str(dest),
    ]
    _run(cmd, cwd=work)


def _video_filter(ffmpeg, vod, clip, work, crop_mode, width, height, ass_name) -> str:
    captions = f"subtitles={ass_name}"
    if height > width * 1.1:
        return (
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            f"crop=1080:1920,setsar=1,{captions}[vout]"
        )
    if crop_mode == "facecam":
        face = _face_crop(ffmpeg, vod, clip, work, width, height)
        fx, fy, fw, fh = face
        return (
            f"[0:v]split[base][face_src];"
            f"[face_src]crop={fw}:{fh}:{fx}:{fy},"
            "scale=1080:720:force_original_aspect_ratio=increase,crop=1080:720,setsar=1[face];"
            "[base]scale=1080:1200:force_original_aspect_ratio=increase,crop=1080:1200,setsar=1[game];"
            f"[face][game]vstack=inputs=2,{captions}[vout]"
        )
    return (
        "[0:v]split[bg_src][fg_src];"
        "[bg_src]scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,boxblur=20:2[bg];"
        "[fg_src]scale=1080:-2:force_original_aspect_ratio=decrease[fg];"
        "[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,"
        f"{captions}[vout]"
    )


def _face_crop(ffmpeg, vod, clip, work, width, height) -> tuple[int, int, int, int]:
    """Largest face, as an even crop box. Falls back to the top-right corner."""
    midpoint = clip["start"] + (clip["end"] - clip["start"]) / 2
    frame_path = work / "face_frame.jpg"
    fallback = _corner_crop(width, height)
    try:
        _run(
            [
                ffmpeg, "-y", "-ss", f"{midpoint:.3f}",
                "-i", str(vod), "-frames:v", "1", str(frame_path),
            ]
        )
    except PipelineError:
        return fallback
    try:
        import cv2
    except ImportError:
        return fallback
    frame = cv2.imread(str(frame_path))
    if frame is None:
        return fallback
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    faces = cv2.CascadeClassifier(cascade_path).detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )
    if len(faces) == 0:
        return fallback
    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    frame_h, frame_w = frame.shape[:2]
    cx = x + w / 2
    cy = y + h / 2
    box_w = min(frame_w, max(w * 2.4, frame_w * 0.34))
    box_h = min(frame_h, box_w * 1.15)
    box_w = min(frame_w, box_h / 1.15)
    left = int(max(0, min(cx - box_w / 2, frame_w - box_w)))
    top = int(max(0, min(cy - box_h / 2, frame_h - box_h)))
    return _even_box(left, top, int(box_w), int(box_h), frame_w, frame_h)


def _corner_crop(width: int, height: int) -> tuple[int, int, int, int]:
    box_w = max(2, int(width * 0.40))
    box_h = max(2, int(height * 0.46))
    left = max(0, width - box_w)
    return _even_box(left, 0, box_w, box_h, width, height)


def _even_box(x, y, w, h, frame_w, frame_h) -> tuple[int, int, int, int]:
    w = max(2, w - (w % 2))
    h = max(2, h - (h % 2))
    x = max(0, min(x - (x % 2), frame_w - w))
    y = max(0, min(y - (y % 2), frame_h - h))
    if x % 2:
        x -= 1
    if y % 2:
        y -= 1
    return x, y, w, h


def _ass(segments: list[dict], start: float, end: float) -> str:
    events = []
    for segment in _window(segments, start, end):
        cue_start = max(0.0, segment["start"] - start)
        cue_end = max(cue_start + 0.2, segment["end"] - start)
        text = _ass_escape(segment["text"])
        events.append(
            f"Dialogue: 0,{_ass_time(cue_start)},{_ass_time(cue_end)},Default,,0,0,0,,{text}"
        )
    if not events:
        events.append("Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,")
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,62,&H00FFFFFF,&H000000FF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,4,0,2,70,70,150,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    return header + "\n".join(events) + "\n"


def _ass_escape(text: str) -> str:
    return (
        text.replace("\\", " ")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\n", " ")
    )


def _ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remain = seconds % 60
    return f"{hours}:{minutes:02d}:{remain:05.2f}"


def _clock(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remain = divmod(seconds, 3600)
    minutes, secs = divmod(remain, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _slug(title: str, index: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:40]
    if not cleaned:
        cleaned = "short"
    return f"{index:02d}_{cleaned}.mp4"


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Cut Shorts from an OBS VOD")
    parser.add_argument("--vod", default="./currentVod", help="Video file or folder")
    parser.add_argument("--examples", default="./my best shorts", help="Example Shorts folder")
    parser.add_argument("--clips", type=int, default=6)
    parser.add_argument("--crop", choices=CROP_MODES, default="scale")
    parser.add_argument("--out", default="shorts_out", help="Output folder name")
    args = parser.parse_args(argv)

    def cli_progress(fraction: float, message: str) -> None:
        print(f"[{fraction:5.0%}] {message}", file=sys.stderr)

    try:
        paths, metadata = generate_shorts(
            vod_path=args.vod,
            examples_dir=args.examples,
            num_clips=args.clips,
            crop_mode=args.crop,
            output_dir=args.out,
            progress=cli_progress,
        )
    except PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"paths": paths, "metadata": metadata}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
