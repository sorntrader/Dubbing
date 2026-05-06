"""ปรับความยาวของ TTS clip ให้พอดี segment เดิม

ใช้ pyrubberband (preserve pitch) ถ้ามี — ไม่งั้น fallback ใช้ librosa.effects.time_stretch
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from .utils import Segment

log = logging.getLogger(__name__)


def _load(path: str | Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), sr


def _stretch(audio: np.ndarray, sr: int, ratio: float,
             preserve_pitch: bool) -> np.ndarray:
    """ratio > 1 = เร็วขึ้น (เสียงสั้นลง), < 1 = ช้าลง"""
    if abs(ratio - 1.0) < 1e-3:
        return audio
    if preserve_pitch:
        try:
            import pyrubberband as pyrb
            return pyrb.time_stretch(audio, sr, ratio)
        except Exception as e:  # noqa: BLE001
            log.warning("rubberband unavailable (%s) — falling back to librosa", e)
    import librosa
    return librosa.effects.time_stretch(audio, rate=ratio)


def fit_segments(segments: list[Segment],
                 max_speedup: float = 1.4,
                 min_slowdown: float = 0.85,
                 preserve_pitch: bool = True) -> list[Segment]:
    """แก้ไฟล์ใน-place: เขียนทับ seg.audio_path ด้วยเวอร์ชันยืด/หด"""
    for seg in segments:
        if not seg.audio_path:
            continue
        audio, sr = _load(seg.audio_path)
        cur = len(audio) / sr
        target = seg.duration
        if cur <= 0 or target <= 0:
            continue
        ratio = cur / target  # ต้องการให้ยาว target → ratio = ปัจจุบัน/เป้าหมาย
        ratio = max(min_slowdown, min(max_speedup, ratio))
        stretched = _stretch(audio, sr, ratio, preserve_pitch)
        sf.write(seg.audio_path, stretched, sr)
        log.debug("seg %.2f-%.2f: %.2fs → %.2fs (ratio=%.2f)",
                  seg.start, seg.end, cur, len(stretched) / sr, ratio)
    return segments
