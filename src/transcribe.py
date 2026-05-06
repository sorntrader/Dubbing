"""ASR ภาษาจีน + รวมกับ diarization → Segment list"""
from __future__ import annotations

import logging
from pathlib import Path

from faster_whisper import WhisperModel

from .utils import Segment, pick_compute_type, pick_device

log = logging.getLogger(__name__)


def transcribe(audio_wav: str | Path,
               model_name: str = "large-v3",
               device: str = "auto",
               compute_type: str = "auto",
               language: str = "zh") -> list[dict]:
    """ถอดเสียงทั้งไฟล์ → list of {start, end, text, words}"""
    dev = pick_device(device)
    # faster-whisper รองรับ cuda/cpu (ยังไม่ MPS) — fallback บน mac
    if dev == "mps":
        dev = "cpu"
    ct = pick_compute_type(dev, compute_type)

    log.info("Loading whisper %s on %s (%s)", model_name, dev, ct)
    model = WhisperModel(model_name, device=dev, compute_type=ct)

    segments_iter, info = model.transcribe(
        str(audio_wav),
        language=language,
        word_timestamps=True,
        vad_filter=True,
    )
    out: list[dict] = []
    for seg in segments_iter:
        words = []
        if seg.words:
            for w in seg.words:
                words.append({"start": w.start, "end": w.end, "word": w.word})
        out.append({
            "start": float(seg.start),
            "end": float(seg.end),
            "text": seg.text.strip(),
            "words": words,
        })
    log.info("Transcribed %d ASR segments", len(out))
    return out


def assign_speakers(asr_segments: list[dict],
                    turns: list[tuple[float, float, str]]) -> list[Segment]:
    """ผูก speaker_label กับ ASR segment โดยดูว่า segment กลางอยู่ใน turn ไหน
    (ถ้าไม่มี diarization ใส่ turns=[] จะได้ speaker เดียว 'SPEAKER_00')
    """
    out: list[Segment] = []
    for s in asr_segments:
        mid = (s["start"] + s["end"]) / 2
        speaker = "SPEAKER_00"
        for ts, te, sp in turns:
            if ts <= mid <= te:
                speaker = sp
                break
        out.append(Segment(
            start=s["start"], end=s["end"], speaker=speaker,
            text_src=s["text"], words=s["words"],
        ))
    return out
