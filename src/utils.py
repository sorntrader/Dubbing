"""Shared helpers: device detection, paths, logging, JSON segment IO."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_compute_type(device: str, pref: str = "auto") -> str:
    """For faster-whisper."""
    if pref != "auto":
        return pref
    return "float16" if device == "cuda" else "int8"


@dataclass
class Segment:
    """หนึ่ง segment = หนึ่งช่วงพูด (หลัง diarize+ASR แล้ว)"""
    start: float
    end: float
    speaker: str               # 'SPEAKER_00', 'SPEAKER_01', ...
    text_src: str              # ข้อความจีน
    text_tgt: str = ""         # ข้อความไทย (เติมหลัง translate)
    audio_path: str = ""       # path ของ TTS ไทยที่สังเคราะห์แล้ว
    words: list[dict] = field(default_factory=list)  # word-level จาก whisper

    @property
    def duration(self) -> float:
        return self.end - self.start


def save_segments(segments: list[Segment], path: str | Path) -> None:
    Path(path).write_text(
        json.dumps([asdict(s) for s in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_segments(path: str | Path) -> list[Segment]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Segment(**d) for d in data]


def ensure_dir(p: str | Path) -> Path:
    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path


def env_or_raise(key: str) -> str:
    val = os.environ.get(key)
    if not val:
        raise RuntimeError(f"Missing env var: {key}")
    return val
