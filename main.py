"""CLI entrypoint สำหรับโปรแกรมพากย์เสียงจีน → ไทย

ใช้:
    python main.py path/to/video.mp4
    python main.py path/to/video.mp4 --config config.yaml
    python main.py path/to/video.mp4 --no-lipsync
    python main.py path/to/video.mp4 --lipsync          # บังคับเปิด (ต้องมี CUDA)

ขั้นตอนติดตั้ง (ครั้งแรก):
    1) brew install ffmpeg rubberband
    2) brew install python@3.11             # ‼️ ห้ามใช้ 3.13
    3) rm -rf .venv && python3.11 -m venv .venv && source .venv/bin/activate
    4) pip install -r requirements.txt
    5) pip install git+https://github.com/myshell-ai/MeloTTS.git
       python -m unidic download
    6) pip install git+https://github.com/myshell-ai/OpenVoice.git
       # ดาวน์โหลด OpenVoice V2 checkpoints แล้ววางที่ models/openvoice_v2/
    7) export HF_TOKEN=hf_xxx                # สำหรับ pyannote
       (อย่าลืม accept terms ที่ HF page ของ pyannote/speaker-diarization-3.1
        และ pyannote/segmentation-3.0)

Output:
    output/<videoname>.dub.mp4      — พากย์ไทยแล้ว ยังไม่ lip-sync
    output/<videoname>.lipsync.mp4  — ถ้าเปิด lipsync (CUDA only)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.pipeline import run


def main() -> int:
    p = argparse.ArgumentParser(description="Chinese video → Thai dubbed video")
    p.add_argument("video", help="path to input video (.mp4 / .mkv / etc.)")
    p.add_argument("--config", default="config.yaml", help="config YAML path")
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--lipsync", dest="lipsync", action="store_true",
                     help="บังคับเปิด Wav2Lip (ต้องมี CUDA)")
    grp.add_argument("--no-lipsync", dest="lipsync", action="store_false",
                     help="ข้าม lip-sync (default บน mac)")
    p.set_defaults(lipsync=None)
    args = p.parse_args()

    if not Path(args.video).exists():
        print(f"video not found: {args.video}", file=sys.stderr)
        return 1

    skip = None if args.lipsync is None else (not args.lipsync)
    out = run(args.video, config_path=args.config, skip_lipsync=skip)
    print(f"\nDone → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
