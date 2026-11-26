# Shortform Studio

A local Streamlit application that turns a YouTube video or uploaded MP4 into word-synchronized, captioned 9:16 clips. Video download, speech recognition, crop/render, and files stay local. If Gemini selection is enabled, the timestamped transcript is sent to Gemini 2.5 Flash to rank hooks.

## Requirements

- Python 3.10–3.12
- FFmpeg and ffprobe installed and available on `PATH`
- A few GB of free disk space for Whisper models, source video, and output clips
- Optional: NVIDIA CUDA-compatible hardware and drivers for faster Whisper transcription
- Optional: Gemini API key for semantic hook selection

Install FFmpeg using your operating system's package manager or the [FFmpeg download page](https://ffmpeg.org/download.html). On Windows, restart the terminal after adding FFmpeg's `bin` directory to `PATH`.

## Install and run

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. The first Whisper run downloads the selected model. CUDA is attempted when PyTorch reports it is available; if model initialization fails, processing retries on CPU with `int8`.

## Use

1. Choose YouTube URL or Upload Local MP4 in the sidebar.
2. Select the Whisper model, duration range, clip count, crop mode, and caption colors/layout.
3. Optionally enter a Gemini key and enable semantic hook selection. Without it, candidate clips are ranked by speech density. Gemini results are checked and snapped to Whisper word boundaries.
4. Click **Generate clips**. Videos and a ZIP bundle are saved under `output_clips/<run-id>/` and are available for download in the dashboard.

Smart face-tracking uses OpenCV's bundled Haar cascade and smoothly follows the largest detected face. If a frame has no face, the crop holds its previous position (initially centered). Center Crop mode is faster and uses FFmpeg directly.

## Notes

- YouTube availability and yt-dlp compatibility can change. Some videos may require authentication, be unavailable in your region, or disallow downloading.
- Short clips with no recognized speech cannot receive word-synchronized captions and are not selected.
- FFmpeg must include `libx264`, AAC, and the `ass` subtitle filter. These are present in most standard builds.
- GPU-enabled PyTorch installation varies by CUDA version and operating system. If the default package install does not match your CUDA setup, install the matching PyTorch build from the official PyTorch instructions.
- Keep API keys private. The Gemini key is used for the current Streamlit session and is not written into the project output.
