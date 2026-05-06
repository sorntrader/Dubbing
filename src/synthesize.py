"""TTS ไทย + voice cloning per speaker

กลยุทธ์ open-source ที่รองรับ "ภาษาไทย + clone เสียงตัวละคร":
  1) MeloTTS (Thai)  — สังเคราะห์เสียงไทยโทน base (พูดถูกตามอักขระ)
  2) OpenVoice V2 ToneColorConverter — เปลี่ยน timbre ของ output ให้เหมือน
     reference clip ของแต่ละ speaker (language-agnostic)

ติดตั้ง (ทำใน venv ของโปรเจกต์):
    pip install git+https://github.com/myshell-ai/MeloTTS.git
    python -m unidic download                # MeloTTS ต้องการ
    pip install git+https://github.com/myshell-ai/OpenVoice.git
    # ดาวน์โหลด checkpoint ของ OpenVoice V2:
    #   https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip
    # แตกไว้ที่ models/openvoice_v2/

Fallback: ถ้าตั้งค่า base_tts=gtts จะใช้ gTTS (เสียงผู้หญิงไทยมาตรฐาน, ไม่มี clone)
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import soundfile as sf

from .utils import Segment, ensure_dir, pick_device

log = logging.getLogger(__name__)


# ────────────── base TTS ──────────────

class _MeloTTS:
    def __init__(self, language: str = "TH", device: str = "auto"):
        from melo.api import TTS  # type: ignore
        self.device = pick_device(device)
        self.model = TTS(language=language, device=self.device)
        self.speaker_id = list(self.model.hps.data.spk2id.values())[0]

    def synth(self, text: str, out_path: str | Path, speed: float = 1.0) -> Path:
        out_path = Path(out_path)
        self.model.tts_to_file(text, self.speaker_id, str(out_path), speed=speed)
        return out_path


class _GTTS:
    def __init__(self, language: str = "th", **_):
        from gtts import gTTS  # type: ignore
        self._gtts = gTTS
        self.lang = language.lower()

    def synth(self, text: str, out_path: str | Path, speed: float = 1.0) -> Path:
        out_path = Path(out_path)
        tmp_mp3 = out_path.with_suffix(".mp3")
        self._gtts(text=text, lang=self.lang).save(str(tmp_mp3))
        # convert mp3 → wav ผ่าน ffmpeg เพื่อให้ downstream ใช้ง่าย
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-i", str(tmp_mp3), str(out_path)],
                       check=True, capture_output=True)
        tmp_mp3.unlink(missing_ok=True)
        return out_path


# ────────────── voice cloner ──────────────

class _OpenVoiceConverter:
    """ครอบ ToneColorConverter ของ OpenVoice V2

    เก็บ source SE (จาก base TTS) + target SE (จาก reference clip ของ speaker)
    """
    def __init__(self, ckpt_dir: str | Path = "models/openvoice_v2",
                 device: str = "auto"):
        from openvoice.api import ToneColorConverter  # type: ignore
        from openvoice import se_extractor  # type: ignore
        self.se_extractor = se_extractor
        self.device = pick_device(device)
        ckpt_dir = Path(ckpt_dir)
        self.converter = ToneColorConverter(
            str(ckpt_dir / "converter" / "config.json"),
            device=self.device,
        )
        self.converter.load_ckpt(str(ckpt_dir / "converter" / "checkpoint.pth"))
        self._target_se_cache: dict[str, object] = {}
        self._tmp = ensure_dir("work/openvoice_tmp")

    def _target_se(self, ref_wav: Path) -> object:
        key = str(ref_wav)
        if key not in self._target_se_cache:
            se, _ = self.se_extractor.get_se(str(ref_wav), self.converter,
                                             vad=True)
            self._target_se_cache[key] = se
        return self._target_se_cache[key]

    def convert(self, base_wav: Path, ref_wav: Path, out_wav: Path) -> Path:
        # source SE = ของ base TTS (จะคำนวณครั้งแรกแล้ว cache ที่ฝั่งภายใน)
        src_se, _ = self.se_extractor.get_se(str(base_wav), self.converter, vad=True)
        tgt_se = self._target_se(ref_wav)
        self.converter.convert(
            audio_src_path=str(base_wav),
            src_se=src_se, tgt_se=tgt_se,
            output_path=str(out_wav),
            message="@dubbing",
        )
        return out_wav


# ────────────── public API ──────────────

def synthesize_segments(segments: list[Segment],
                        references: dict[str, Path],
                        out_dir: str | Path,
                        base_tts: str = "melotts",
                        voice_clone: str = "openvoice_v2",
                        language: str = "TH",
                        speed: float = 1.0,
                        device: str = "auto") -> list[Segment]:
    out_dir = ensure_dir(out_dir)

    if base_tts == "melotts":
        tts = _MeloTTS(language=language, device=device)
    elif base_tts == "gtts":
        tts = _GTTS(language=language)
    else:
        raise ValueError(f"Unknown base_tts: {base_tts}")

    cloner = None
    if voice_clone == "openvoice_v2":
        cloner = _OpenVoiceConverter(device=device)
    elif voice_clone not in (None, "none"):
        raise ValueError(f"Unknown voice_clone: {voice_clone}")

    for i, seg in enumerate(segments):
        if not seg.text_tgt:
            continue
        base_wav = out_dir / f"seg_{i:04d}_base.wav"
        tts.synth(seg.text_tgt, base_wav, speed=speed)

        if cloner and seg.speaker in references:
            final_wav = out_dir / f"seg_{i:04d}.wav"
            cloner.convert(base_wav, references[seg.speaker], final_wav)
            base_wav.unlink(missing_ok=True)
        else:
            final_wav = out_dir / f"seg_{i:04d}.wav"
            os.replace(base_wav, final_wav)

        seg.audio_path = str(final_wav)
        log.info("[%d/%d] %s synthesized", i + 1, len(segments), seg.speaker)

    return segments
