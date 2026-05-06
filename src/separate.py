"""แยก vocals กับ background (เพลง+SFX) ด้วย Demucs

ทำไมต้องแยก? เพราะเราจะลบเสียงพูดจีนออก แต่ยังเก็บเสียงเพลง/effects เดิมไว้
แล้วเอาเสียงไทย dub มาใส่ทับ
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def separate(audio_wav: str | Path, out_dir: str | Path,
             model: str = "htdemucs") -> tuple[Path, Path]:
    """รัน demucs CLI — output: (vocals.wav, bgm.wav)

    demucs จะสร้าง <out_dir>/<model>/<stem>/{vocals,bass,drums,other}.wav
    เรา mix bass+drums+other เป็น bgm
    """
    audio_wav = Path(audio_wav)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Demucs separation: %s", audio_wav)
    subprocess.run(
        ["python", "-m", "demucs.separate",
         "-n", model,
         "-o", str(out_dir),
         "--two-stems", "vocals",   # เร็วกว่า: ได้ vocals + no_vocals
         str(audio_wav)],
        check=True,
    )

    stem = audio_wav.stem
    base = out_dir / model / stem
    vocals = base / "vocals.wav"
    bgm = base / "no_vocals.wav"
    if not vocals.exists() or not bgm.exists():
        raise RuntimeError(f"Demucs output missing in {base}")
    return vocals, bgm
