"""คัด clip อ้างอิงสำหรับแต่ละ speaker (ใช้ใน voice cloning)

กลยุทธ์: เลือก turn ที่ยาวที่สุดของแต่ละ speaker จากผลลัพธ์ diarization,
ตัดออกมาเป็น wav ~5-10 วินาที (ยาวเกินไปก็เปลือง, สั้นไปก็ clone ไม่เหมือน)
"""
from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import soundfile as sf

log = logging.getLogger(__name__)


def extract_references(vocals_wav: str | Path,
                       turns: list[tuple[float, float, str]],
                       out_dir: str | Path,
                       max_seconds: float = 8.0,
                       min_seconds: float = 3.0) -> dict[str, Path]:
    """Returns: {speaker_label: Path to reference wav}"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_speaker: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for s, e, sp in turns:
        by_speaker[sp].append((s, e))

    audio, sr = sf.read(str(vocals_wav))
    refs: dict[str, Path] = {}

    for speaker, segs in by_speaker.items():
        # เรียงตามความยาว ยาวสุดก่อน
        segs_sorted = sorted(segs, key=lambda x: x[1] - x[0], reverse=True)
        chosen = None
        for s, e in segs_sorted:
            if e - s >= min_seconds:
                chosen = (s, min(e, s + max_seconds))
                break
        if chosen is None:  # ไม่มี turn ยาวพอ — รวม turn สั้นๆ
            log.warning("Speaker %s has no turn >= %ss; concatenating short ones",
                        speaker, min_seconds)
            buf = []
            total = 0.0
            for s, e in segs_sorted:
                buf.append(audio[int(s * sr):int(e * sr)])
                total += e - s
                if total >= min_seconds:
                    break
            if not buf:
                continue
            import numpy as np
            clip = np.concatenate(buf)
        else:
            s, e = chosen
            clip = audio[int(s * sr):int(e * sr)]

        out_path = out_dir / f"ref_{speaker}.wav"
        sf.write(str(out_path), clip, sr)
        refs[speaker] = out_path
        log.info("Reference for %s: %.2fs → %s", speaker, len(clip) / sr, out_path)

    return refs
