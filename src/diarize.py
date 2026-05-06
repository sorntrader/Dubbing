"""Speaker diarization: ใครพูดตอนไหน

ใช้ pyannote/speaker-diarization-3.1 — ต้อง:
  1) สมัคร HF account, ไป accept conditions ที่
     https://huggingface.co/pyannote/speaker-diarization-3.1
     และ https://huggingface.co/pyannote/segmentation-3.0
  2) สร้าง access token: https://huggingface.co/settings/tokens
  3) export HF_TOKEN=hf_xxx
"""
from __future__ import annotations

import logging
from pathlib import Path

from pyannote.audio import Pipeline

from .utils import env_or_raise, pick_device

log = logging.getLogger(__name__)


def diarize(audio_wav: str | Path,
            model: str = "pyannote/speaker-diarization-3.1",
            min_speakers: int | None = None,
            max_speakers: int | None = None,
            device: str = "auto") -> list[tuple[float, float, str]]:
    """Returns: list of (start, end, speaker_label) เรียงตามเวลา"""
    token = env_or_raise("HF_TOKEN")
    pipeline = Pipeline.from_pretrained(model, use_auth_token=token)

    import torch
    dev = pick_device(device)
    pipeline.to(torch.device(dev if dev != "mps" else "cpu"))  # pyannote ยังรองรับ mps ไม่เต็ม

    log.info("Running diarization on %s (device=%s)", audio_wav, dev)
    kw: dict = {}
    if min_speakers is not None:
        kw["min_speakers"] = min_speakers
    if max_speakers is not None:
        kw["max_speakers"] = max_speakers

    diarization = pipeline(str(audio_wav), **kw)

    turns: list[tuple[float, float, str]] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append((float(turn.start), float(turn.end), speaker))
    turns.sort(key=lambda t: t[0])
    log.info("Found %d turns, %d speakers",
             len(turns), len({t[2] for t in turns}))
    return turns
