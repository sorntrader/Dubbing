"""ประกอบ track สุดท้าย:
   timeline ว่าง (ความยาว = video เดิม)
   + วาง TTS clip ของแต่ละ segment ที่ตำแหน่งเดิม
   + mix กับ BGM (vocals ถูกเอาออกแล้ว) ถ้ามี
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from .utils import Segment

log = logging.getLogger(__name__)


def _load_mono(path: str | Path, target_sr: int) -> np.ndarray:
    audio, sr = sf.read(str(path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        import librosa
        audio = librosa.resample(audio.astype(np.float32),
                                 orig_sr=sr, target_sr=target_sr)
    return audio.astype(np.float32)


def build_dubbed_track(segments: list[Segment],
                       total_duration: float,
                       out_wav: str | Path,
                       sr: int = 24000,
                       bgm_path: str | Path | None = None,
                       bgm_gain: float = 0.6,
                       voice_gain: float = 1.0) -> Path:
    n = int(total_duration * sr) + sr  # +1s กันขอบ
    track = np.zeros(n, dtype=np.float32)

    for seg in segments:
        if not seg.audio_path:
            continue
        clip = _load_mono(seg.audio_path, sr)
        start_idx = int(seg.start * sr)
        end_idx = start_idx + len(clip)
        if end_idx > n:
            clip = clip[: n - start_idx]
            end_idx = n
        track[start_idx:end_idx] += voice_gain * clip

    if bgm_path is not None:
        bgm = _load_mono(bgm_path, sr)
        if len(bgm) < n:
            bgm = np.pad(bgm, (0, n - len(bgm)))
        else:
            bgm = bgm[:n]
        track = track + bgm_gain * bgm

    # normalize เบาๆ กัน clipping
    peak = float(np.max(np.abs(track)))
    if peak > 0.99:
        track = track * (0.99 / peak)

    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), track, sr)
    log.info("Wrote dubbed track: %s (%.2fs)", out_wav, len(track) / sr)
    return out_wav
