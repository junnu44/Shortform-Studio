"""Streamlit dashboard for creating local AI-assisted vertical video clips."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path

import streamlit as st

from processor import (
    MODEL_SIZES, download_video, ffmpeg_path, get_video_duration,
    render_vertical_clip, select_hooks_by_density, select_hooks_with_gemini,
    transcribe_with_words,
)

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "output_clips"


def _progress_callback(status, value):
    status_box.info(status)
    progress_bar.progress(max(0.0, min(1.0, value)))


st.set_page_config(page_title="Shortform Studio", page_icon="✂️", layout="wide")
st.markdown("""
<style>
  .stApp { background: radial-gradient(ellipse at 15% 0%, #18233a 0, #0e1117 45%); }
  [data-testid="stSidebar"] { background: #111722; }
  .hero { padding: 1.3rem 0 .5rem; }
  .hero h1 { font-size: 2.45rem; letter-spacing: -.04em; margin-bottom: .2rem; }
  .hero p { color: #aab5c6; font-size: 1.05rem; }
  .metric-card { background: #171e2b; border: 1px solid #273247; border-radius: 14px; padding: 16px 18px; }
  .clip-card { background: #141b26; border: 1px solid #263248; padding: 16px; border-radius: 14px; margin: 8px 0 16px; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("✂️ Clip settings")
    input_mode = st.radio("Input source", ["YouTube URL", "Upload Local MP4"])
    youtube_url = ""
    uploaded = None
    if input_mode == "YouTube URL":
        youtube_url = st.text_input("YouTube video URL", placeholder="https://www.youtube.com/watch?v=...")
    else:
        uploaded = st.file_uploader("Choose an MP4 video", type=["mp4"], help="Video processing runs locally on this machine.")
    model_size = st.selectbox("Whisper model size", MODEL_SIZES, index=1,
                              help="Larger models can be more accurate but use more memory and run slower.")
    st.subheader("Clip length and count")
    min_duration = st.slider("Minimum duration (seconds)", 10, 120, 25)
    max_duration = st.slider("Maximum duration (seconds)", 15, 180, 55)
    if max_duration < min_duration:
        max_duration = min_duration
        st.caption("Maximum duration adjusted to match the minimum.")
    clip_count = st.slider("Number of clips", 1, 10, 3)
    crop_mode = st.radio("Cropping mode", ["Center Crop (Fast)", "Smart Face-Tracking Crop (OpenCV)"])
    st.subheader("Animated captions")
    words_per_chunk = st.slider("Words per caption chunk", 1, 5, 3)
    text_color = st.color_picker("Caption text color", "#FFFF00")
    highlight_color = st.color_picker("Active word color", "#00FF00")
    margin_v = st.slider("Caption vertical position (MarginV)", 100, 800, 420, 10,
                         help="Higher values position captions farther from the bottom edge.")
    st.subheader("AI hook selection")
    api_key = st.text_input("Gemini API key (optional)", value=os.getenv("GEMINI_API_KEY", ""), type="password")
    use_gemini = st.checkbox("Use Gemini semantic hook selection", value=bool(api_key), disabled=not bool(api_key),
                             help="When enabled, transcript text is sent to Gemini 2.5 Flash.")
    st.caption("Without Gemini, local speech-density scoring ranks candidate clips.")
    generate = st.button("Generate clips", type="primary", use_container_width=True)

st.markdown('<div class="hero"><h1>Shortform Studio</h1><p>Turn long videos into ready-to-post vertical clips, right on your machine.</p></div>', unsafe_allow_html=True)
ffmpeg = ffmpeg_path()
if ffmpeg:
    st.success(f"FFmpeg ready · {ffmpeg}", icon="✅")
else:
    st.error("FFmpeg was not found. Install FFmpeg and add its bin folder to PATH, then restart Streamlit.", icon="⚠️")
if crop_mode.startswith("Smart"):
    try:
        import cv2  # noqa: F401
        st.caption("OpenCV face tracking is available.")
    except ImportError:
        st.warning("Smart crop requires opencv-python-headless. Install the dependencies in requirements.txt.")

status_box = st.empty()
progress_bar = st.progress(0)

if generate:
    if not ffmpeg:
        st.error("Install FFmpeg before generating clips.")
    elif input_mode == "YouTube URL" and not youtube_url.strip():
        st.error("Enter a YouTube URL to continue.")
    elif input_mode == "Upload Local MP4" and uploaded is None:
        st.error("Upload an MP4 file to continue.")
    elif max_duration <= 0:
        st.error("Maximum clip duration must be greater than zero.")
    else:
        run_id = uuid.uuid4().hex[:10]
        run_dir = OUTPUT_ROOT / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            with st.spinner("Processing your video..."):
                if input_mode == "YouTube URL":
                    source = download_video(youtube_url.strip(), run_dir, _progress_callback)
                else:
                    source = run_dir / "source.mp4"
                    source.write_bytes(uploaded.getvalue())
                    _progress_callback("Saved uploaded MP4", 0.2)
                duration = get_video_duration(source)
                if duration < min_duration:
                    raise RuntimeError(f"The source video is only {duration:.1f}s, shorter than your {min_duration}s minimum clip length.")
                words = transcribe_with_words(source, model_size, _progress_callback)
                _progress_callback(f"Transcription complete · {len(words):,} words", 0.56)
                if use_gemini and api_key.strip():
                    try:
                        clips = select_hooks_with_gemini(words, api_key.strip(), min_duration, max_duration, clip_count)
                        if not clips:
                            st.warning("Gemini did not return valid clips; using local speech-density scoring.")
                            clips = select_hooks_by_density(words, min_duration, max_duration, clip_count)
                    except RuntimeError as exc:
                        st.warning(f"{exc} Falling back to local speech-density scoring.")
                        clips = select_hooks_by_density(words, min_duration, max_duration, clip_count)
                else:
                    clips = select_hooks_by_density(words, min_duration, max_duration, clip_count)
                if not clips:
                    raise RuntimeError("No clips fit the selected duration. Try shorter minimum and maximum durations.")
                progress = st.progress(0.58)
                stage = st.empty()
                outputs = []
                for index, clip in enumerate(clips, start=1):
                    output = run_dir / f"clip_{index:02d}.mp4"
                    stage.info(f"Rendering clip {index} of {len(clips)} · {clip['end'] - clip['start']:.1f}s")
                    render_vertical_clip(source, clip, output, crop_mode=crop_mode,
                        words_per_chunk=words_per_chunk, text_color=text_color,
                        highlight_color=highlight_color, margin_v=margin_v)
                    outputs.append(output)
                    progress.progress(0.58 + 0.4 * index / len(clips))
                transcript_path = run_dir / "transcript.json"
                transcript_path.write_text(json.dumps(words, ensure_ascii=False, indent=2), encoding="utf-8")
                archive = run_dir / "shorts_bundle.zip"
                with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                    for path in outputs:
                        bundle.write(path, path.name)
                    bundle.write(transcript_path, transcript_path.name)
                st.session_state["latest_run"] = {"run_id": run_id, "directory": str(run_dir),
                    "outputs": [str(path) for path in outputs], "archive": str(archive),
                    "clips": [{key: clip[key] for key in ("title", "hook_text", "start", "end", "score")} for clip in clips]}
                progress.empty()
                stage.success(f"Done · {len(outputs)} clips rendered · {duration / 60:.1f} minute source")
                status_box.success("Your clips are ready.")
        except Exception as exc:
            status_box.empty()
            st.error(str(exc))

latest = st.session_state.get("latest_run")
if latest:
    st.divider()
    header_left, header_right = st.columns([3, 1])
    with header_left:
        st.subheader("Your clips")
        st.caption(f"Run {latest['run_id']} · Saved locally in output_clips/{latest['run_id']}")
    with header_right:
        archive_path = Path(latest["archive"])
        if archive_path.exists():
            st.download_button("Download all clips (.zip)", archive_path.read_bytes(),
                file_name=f"shorts_{latest['run_id']}.zip", mime="application/zip", use_container_width=True)
    for index, (output_path, info) in enumerate(zip(latest["outputs"], latest["clips"]), start=1):
        path = Path(output_path)
        with st.container(border=True):
            video_col, detail_col = st.columns([1, 2])
            with video_col:
                if path.exists():
                    st.video(str(path))
                    st.download_button("Download MP4", path.read_bytes(), file_name=path.name,
                                       mime="video/mp4", key=f"download_{latest['run_id']}_{index}")
            with detail_col:
                st.markdown(f"**Clip {index} · {info.get('title') or 'Selected hook'}**")
                st.write(info.get("hook_text", ""))
                st.caption(f"Source time {info['start']:.1f}s – {info['end']:.1f}s · {info['end'] - info['start']:.1f}s")
                if info.get("score") is not None:
                    st.caption(f"Local speech-density score: {info['score']:.2f}")
else:
    st.info("Choose a source and settings in the sidebar, then select **Generate clips**. Processing runs locally; only the optional Gemini transcript request leaves this machine.")

with st.expander("Setup notes"):
    st.markdown("""
1. Install Python 3.10–3.12 and FFmpeg, then make sure `ffmpeg` and `ffprobe` are available on your PATH.
2. Install packages with `pip install -r requirements.txt`.
3. Start the app with `streamlit run app.py`.

Whisper models download on first use and are cached by faster-whisper. CUDA is selected when available; initialization failures fall back to CPU `int8`. Gemini is optional. YouTube access is handled by yt-dlp and may depend on YouTube availability and local network access.
""")
