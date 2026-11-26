"""ASS subtitle generation for word-synced, animated short-form captions."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def _ass_color(hex_color: str) -> str:
    """Convert #RRGGBB to ASS &HAABBGGRR (fully opaque)."""
    value = hex_color.strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", value):
        raise ValueError(f"Invalid color: {hex_color}")
    red, green, blue = value[0:2], value[2:4], value[4:6]
    return f"&H00{blue.upper()}{green.upper()}{red.upper()}"


def format_ass_time(seconds: float) -> str:
    centiseconds = max(0, round(seconds * 100))
    hours, remainder = divmod(centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    whole_seconds, cs = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}").replace("\n", " ")


def generate_ass_subtitles(
    words: list[dict[str, Any]], clip_start: float, ass_path: str | Path,
    *, words_per_chunk: int = 3, text_color: str = "#FFFF00",
    highlight_color: str = "#00FF00", margin_v: int = 420,
) -> Path:
    """Write word-timed ASS events with an active-word karaoke color sweep."""
    if not 1 <= words_per_chunk <= 5:
        raise ValueError("words_per_chunk must be between 1 and 5")
    primary = _ass_color(text_color)
    highlight = _ass_color(highlight_color)
    path = Path(ass_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"""[Script Info]
ScriptType: v4.00+
WrapStyle: 2
ScaledBorderAndShadow: yes
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial Black,72,{highlight},{primary},&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,5,2,2,70,70,{int(margin_v)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for index in range(0, len(words), words_per_chunk):
        chunk = words[index:index + words_per_chunk]
        if not chunk:
            continue
        start = max(0.0, float(chunk[0]["start"]) - clip_start)
        end = max(start + 0.08, float(chunk[-1]["end"]) - clip_start)
        encoded_words = []
        for word in chunk:
            duration_cs = max(1, round((float(word["end"]) - float(word["start"])) * 100))
            encoded_words.append(rf"{{\kf{duration_cs}}}" + _escape_ass(str(word["word"]).strip().upper()))
        events.append(
            f"Dialogue: 0,{format_ass_time(start)},{format_ass_time(end)},Default,,0,0,0,,"
            + " ".join(encoded_words)
        )
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")
    return path
