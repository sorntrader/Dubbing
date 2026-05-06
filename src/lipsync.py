"""Lip-sync wrapper — ออกแบบให้รันบนเครื่อง CUDA (เช่น RTX 4090)
ไม่ทำงานบน macOS เพราะ Wav2Lip ผูกกับ CUDA มาก

Workflow:
  1) Mac: รัน pipeline หลัก → ได้ output/<name>.dub.mp4 (ยังไม่ lip-sync)
  2) Copy ไปเครื่อง 4090
  3) ที่เครื่อง 4090: clone https://github.com/Rudrabha/Wav2Lip
                     หรือ Easy-Wav2Lip (ดีกว่า มี enhancer)
     แล้วรัน:  python -m src.lipsync \\
                  --video output/<name>.dub.mp4 \\
                  --audio work/<name>/dubbed.wav \\
                  --out output/<name>.lipsync.mp4

หมายเหตุ license: Wav2Lip = research-only
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def lipsync(video: str | Path, audio: str | Path, out_video: str | Path,
            wav2lip_dir: str | Path = "Wav2Lip",
            checkpoint: str = "checkpoints/wav2lip_gan.pth",
            pads: tuple[int, int, int, int] = (0, 10, 0, 0),
            resize_factor: int = 1) -> Path:
    wav2lip_dir = Path(wav2lip_dir)
    inf = wav2lip_dir / "inference.py"
    if not inf.exists():
        raise RuntimeError(
            f"Wav2Lip not found at {wav2lip_dir}. "
            "Clone https://github.com/Rudrabha/Wav2Lip and download checkpoint."
        )

    out_video = Path(out_video)
    out_video.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python", str(inf),
        "--checkpoint_path", str(wav2lip_dir / checkpoint),
        "--face", str(video),
        "--audio", str(audio),
        "--outfile", str(out_video),
        "--pads", *map(str, pads),
        "--resize_factor", str(resize_factor),
    ]
    log.info("Running Wav2Lip: %s", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(wav2lip_dir))
    return out_video


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--wav2lip-dir", default="Wav2Lip")
    args = p.parse_args()
    lipsync(args.video, args.audio, args.out, wav2lip_dir=args.wav2lip_dir)
