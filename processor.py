"""Local video processing: download, transcription, hook selection and rendering."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from subtitles import generate_ass_subtitles

Progress = Callable[[str, float], None]
MODEL_SIZES = ("tiny", "base", "small", "medium", "large-v3")


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def ffprobe_path() -> str | None:
    return shutil.which("ffprobe")


def download_video(url: str, destination: Path, progress: Progress | None = None) -> Path:
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed. Install requirements.txt and retry.") from exc
    destination.mkdir(parents=True, exist_ok=True)
    template = str(destination / "source.%(ext)s")
    def hook(data: dict[str, Any]) -> None:
        if progress and data.get("status") == "downloading":
            total = data.get("total_bytes") or data.get("total_bytes_estimate")
            ratio = (data.get("downloaded_bytes", 0) / total) if total else 0
            progress("Downloading source video", min(0.2, ratio * 0.2))
    opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": template,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except Exception as exc:
        raise RuntimeError(f"Could not download this YouTube video: {exc}") from exc
    candidates = sorted(destination.glob("source.*"))
    candidates = [p for p in candidates if p.suffix.lower() not in {".part", ".ytdl"}]
    if not candidates:
        raise RuntimeError("yt-dlp finished without producing a video file.")
    return candidates[0]


def get_video_duration(path: Path) -> float:
    probe = ffprobe_path()
    if not probe:
        raise RuntimeError("ffprobe was not found. Install FFmpeg and add it to PATH.")
    result = subprocess.run(
        [probe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    try:
        return float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError("Could not read the input video's duration.") from exc


def _whisper_device() -> tuple[str, str]:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", "float16"
    except (ImportError, RuntimeError):
        pass
    return "cpu", "int8"


def transcribe_with_words(video_path: Path, model_size: str = "base", progress: Progress | None = None) -> list[dict[str, Any]]:
    if model_size not in MODEL_SIZES:
        raise ValueError(f"Unsupported Whisper model: {model_size}")
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("faster-whisper is not installed. Install requirements.txt and retry.") from exc
    device, compute = _whisper_device()
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute)
    except Exception:
        if device != "cuda":
            raise
        device, compute = "cpu", "int8"
        if progress:
            progress("CUDA initialization failed; using CPU int8", 0.25)
        model = WhisperModel(model_size, device=device, compute_type=compute)
    if progress:
        progress(f"Transcribing with Whisper {model_size} ({device}/{compute})", 0.28)
    segments, _info = model.transcribe(str(video_path), word_timestamps=True, vad_filter=True, beam_size=5)
    words: list[dict[str, Any]] = []
    for segment in segments:
        for item in segment.words or []:
            text = item.word.strip()
            if text:
                words.append({"word": text, "start": float(item.start), "end": float(item.end)})
    if not words:
        raise RuntimeError("No speech was detected. Try another video or a larger Whisper model.")
    return words


def _boundary_snap(words: list[dict[str, Any]], start: float, end: float) -> tuple[int, int] | None:
    starts = [w["start"] for w in words]
    first = min(range(len(words)), key=lambda i: abs(starts[i] - start))
    last = min(range(first, len(words)), key=lambda i: abs(words[i]["end"] - end))
    if last <= first:
        return None
    return first, last


def select_hooks_with_gemini(words: list[dict[str, Any]], api_key: str, min_duration: float,
                             max_duration: float, count: int) -> list[dict[str, Any]]:
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("google-genai is not installed; remove the API key or install requirements.txt.") from exc
    transcript = " ".join(f"[{w['start']:.2f}-{w['end']:.2f}] {w['word']}" for w in words)
    prompt = (
        "Choose engaging, self-contained short video hooks from this timestamped transcript. "
        f"Return only a JSON array with up to {count} objects, each having title, hook_text, start, end. "
        f"Every clip must be between {min_duration:.1f} and {max_duration:.1f} seconds. "
        "Use the timestamps in the transcript and do not invent dialogue.\nTRANSCRIPT:\n" + transcript
    )
    try:
        response = genai.Client(api_key=api_key).models.generate_content(
            model="gemini-2.5-flash", contents=prompt,
            config={"response_mime_type": "application/json", "temperature": 0.2},
        )
        parsed = json.loads(response.text or "[]")
    except Exception as exc:
        raise RuntimeError(f"Gemini hook selection failed: {exc}") from exc
    if isinstance(parsed, dict):
        parsed = parsed.get("clips", [])
    if not isinstance(parsed, list):
        raise RuntimeError("Gemini returned an invalid response. Expected a JSON array.")
    clips: list[dict[str, Any]] = []
    for item in parsed:
        try:
            snap = _boundary_snap(words, float(item["start"]), float(item["end"]))
            if snap is None:
                continue
            first, last = snap
            start, end = words[first]["start"], words[last]["end"]
            if min_duration <= end - start <= max_duration:
                clips.append({"start": start, "end": end, "words": words[first:last + 1],
                              "title": str(item.get("title") or "Untitled hook"),
                              "hook_text": str(item.get("hook_text") or ""), "score": None})
        except (KeyError, TypeError, ValueError):
            continue
    return _rank_nonoverlapping(clips, count)


def select_hooks_by_density(words: list[dict[str, Any]], min_duration: float = 25,
                            max_duration: float = 55, count: int = 3) -> list[dict[str, Any]]:
    """Rank overlapping candidate windows by speech density and prefer diverse clips."""
    if not words:
        return []
    candidates: list[dict[str, Any]] = []
    # Evaluate windows on a five-second grid, then snap both ends to recognized words.
    first_time = words[0]["start"]
    final_time = words[-1]["end"]
    step = max(2.0, min(5.0, min_duration / 5))
    start = first_time
    while start + min_duration <= final_time:
        for duration in (min_duration, (min_duration + max_duration) / 2, max_duration):
            target_end = min(start + duration, final_time)
            begin_i = min(range(len(words)), key=lambda i: abs(words[i]["start"] - start))
            end_i = min(range(begin_i, len(words)), key=lambda i: abs(words[i]["end"] - target_end))
            real_start, real_end = words[begin_i]["start"], words[end_i]["end"]
            actual = real_end - real_start
            if end_i > begin_i and min_duration <= actual <= max_duration:
                selected = words[begin_i:end_i + 1]
                density = len(selected) / max(actual, 0.1)
                # Reward a complete thought at sentence boundaries and a lively opening.
                text = " ".join(w["word"] for w in selected)
                boundary_bonus = 0.08 if re.search(r"[.!?]$", text) else 0
                score = density + boundary_bonus + min(0.15, len(selected[0]["word"]) / 100)
                candidates.append({"start": real_start, "end": real_end, "words": selected,
                                   "title": text[:70].strip(), "hook_text": text[:180], "score": score})
        start += step
    return _rank_nonoverlapping(candidates, count)


def _rank_nonoverlapping(candidates: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    ranked = sorted(candidates, key=lambda c: float(c.get("score") or 0), reverse=True)
    chosen: list[dict[str, Any]] = []
    for clip in ranked:
        if all(clip["end"] <= existing["start"] or clip["start"] >= existing["end"] for existing in chosen):
            chosen.append(clip)
            if len(chosen) >= count:
                break
    return sorted(chosen, key=lambda c: c["start"])


def _filter_path(path: Path) -> str:
    value = str(path.resolve()).replace("\\", "/")
    return value.replace(":", r"\:").replace("'", r"\'")


def _face_crop_video(source: Path, start: float, end: float, output: Path, progress: Progress | None) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for smart face tracking. Install opencv-python-headless.") from exc
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError("OpenCV could not open the source video for face tracking.")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width < 2 or height < 2:
        capture.release()
        raise RuntimeError("Could not read source video dimensions.")
    out_w = max(2, round(height * 9 / 16)) if width / height >= 9 / 16 else width
    out_h = max(2, round(width * 16 / 9)) if width / height < 9 / 16 else height
    out_w -= out_w % 2
    out_h -= out_h % 2
    crop_w, crop_h = min(width, round(height * 9 / 16)), min(height, round(width * 16 / 9))
    crop_w, crop_h = max(2, crop_w - crop_w % 2), max(2, crop_h - crop_h % 2)
    detector = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1080, 1920))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("OpenCV could not initialize the face-tracked video writer.")
    capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    frame_count = max(1, math.ceil((end - start) * fps))
    center_x, center_y = width / 2, height / 2
    for frame_index in range(frame_count):
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(max(24, width // 18), max(24, height // 18)))
        if len(faces):
            x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
            target_x, target_y = x + w / 2, y + h * 0.42
            center_x = center_x * 0.82 + target_x * 0.18
            center_y = center_y * 0.88 + target_y * 0.12
        left = int(max(0, min(width - crop_w, center_x - crop_w / 2)))
        top = int(max(0, min(height - crop_h, center_y - crop_h / 2)))
        crop = frame[top:top + crop_h, left:left + crop_w]
        writer.write(cv2.resize(crop, (1080, 1920), interpolation=cv2.INTER_AREA))
        if progress and frame_index % max(1, int(fps * 4)) == 0:
            progress("Tracking speaker and cropping", min(0.82, 0.60 + 0.18 * frame_index / frame_count))
    writer.release()
    capture.release()


def render_vertical_clip(source_video: Path, clip: dict[str, Any], output_file: Path, *,
                         crop_mode: str = "Center Crop (Fast)", words_per_chunk: int = 3,
                         text_color: str = "#FFFF00", highlight_color: str = "#00FF00",
                         margin_v: int = 420, progress: Progress | None = None) -> Path:
    binary = ffmpeg_path()
    if not binary:
        raise RuntimeError("FFmpeg was not found. Install FFmpeg and add it to PATH.")
    start, end = float(clip["start"]), float(clip["end"])
    duration = end - start
    if duration <= 0:
        raise ValueError("Clip end must be after clip start.")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="clipper-") as temp_dir:
        temp = Path(temp_dir)
        subtitle_file = generate_ass_subtitles(clip["words"], start, temp / "captions.ass",
            words_per_chunk=words_per_chunk, text_color=text_color,
            highlight_color=highlight_color, margin_v=margin_v)
        if crop_mode.startswith("Smart"):
            tracked = temp / "tracked.mp4"
            _face_crop_video(source_video, start, end, tracked, progress)
            command = [binary, "-y", "-i", str(tracked), "-ss", f"{start:.3f}", "-i", str(source_video),
                       "-t", f"{duration:.3f}", "-map", "0:v:0", "-map", "1:a:0?",
                       "-vf", f"ass='{_filter_path(subtitle_file)}'", "-c:v", "libx264", "-preset", "veryfast",
                       "-crf", "21", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(output_file)]
        else:
            video_filter = f"crop=w='min(iw,ih*9/16)':h='min(ih,iw*16/9)':x='(iw-ow)/2':y='(ih-oh)/2',scale=1080:1920,setsar=1,ass='{_filter_path(subtitle_file)}'"
            command = [binary, "-y", "-ss", f"{start:.3f}", "-i", str(source_video), "-t", f"{duration:.3f}",
                       "-vf", video_filter, "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                       "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(output_file)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            output_file.unlink(missing_ok=True)
            detail = result.stderr[-1800:] if result.stderr else "No FFmpeg details available."
            raise RuntimeError(f"FFmpeg could not render {output_file.name}:\n{detail}")
    return output_file
