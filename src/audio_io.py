"""ffmpeg wrappers: extract audio from video, mux dubbed audio back."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def _check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found. Install with: brew install ffmpeg")


def extract_audio(video: str | Path, out_wav: str | Path, sr: int = 16000) -> Path:
    _check_ffmpeg()
    out = Path(out_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video),
         "-vn", "-ac", "1", "-ar", str(sr), "-acodec", "pcm_s16le",
         str(out)],
        check=True,
    )
    return out


def mux(video: str | Path, audio: str | Path, out_video: str | Path) -> Path:
    """แทนที่ audio track เดิมด้วย audio ใหม่ คง video stream เดิมไว้"""
    _check_ffmpeg()
    out = Path(out_video)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y",
         "-i", str(video),
         "-i", str(audio),
         "-c:v", "copy",
         "-c:a", "aac", "-b:a", "192k",
         "-map", "0:v:0", "-map", "1:a:0",
         "-shortest",
         str(out)],
        check=True,
    )
    return out


def slice_wav(audio: str | Path, start: float, end: float, out: str | Path) -> Path:
    _check_ffmpeg()
    o = Path(out)
    o.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(audio),
         "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
         "-c", "copy", str(o)],
        check=True, capture_output=True,
    )
    return o
