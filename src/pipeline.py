"""Orchestrator: วิดีโอจีน → วิดีโอไทย"""
from __future__ import annotations

import logging
from pathlib import Path

import yaml

from . import audio_io, diarize, mix, separate, synthesize, timing, transcribe, translate, voices
from .utils import ensure_dir, load_segments, save_segments, setup_logging

log = logging.getLogger(__name__)


def _probe_duration(media: str | Path) -> float:
    import subprocess, json
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", str(media)]
    )
    return float(json.loads(out)["format"]["duration"])


def run(video: str | Path, config_path: str | Path = "config.yaml",
        skip_lipsync: bool | None = None) -> Path:
    setup_logging()
    cfg = yaml.safe_load(Path(config_path).read_text())

    video = Path(video)
    name = video.stem
    work = ensure_dir(Path(cfg["paths"]["work_dir"]) / name)
    out_dir = ensure_dir(cfg["paths"]["output_dir"])

    # 1) Extract
    raw_audio = audio_io.extract_audio(video, work / "audio.wav",
                                       sr=cfg["audio"]["sample_rate"])

    # 2) Separate vocals/BGM (optional)
    vocals_path = raw_audio
    bgm_path = None
    if cfg["separation"]["enabled"]:
        vocals_path, bgm_path = separate.separate(
            raw_audio, work / "demucs", model=cfg["separation"]["model"],
        )

    # 3) Diarization
    turns = diarize.diarize(
        vocals_path,
        model=cfg["diarization"]["model"],
        min_speakers=cfg["diarization"]["min_speakers"],
        max_speakers=cfg["diarization"]["max_speakers"],
    )

    # 4) ASR (จีน)
    asr_segments = transcribe.transcribe(
        vocals_path,
        model_name=cfg["asr"]["model"],
        device=cfg["asr"]["device"],
        compute_type=cfg["asr"]["compute_type"],
        language=cfg["asr"]["language"],
    )
    segments = transcribe.assign_speakers(asr_segments, turns)
    save_segments(segments, work / "segments_zh.json")

    # 5) Translate → Thai
    segments = translate.translate_segments(
        segments,
        model_name=cfg["translation"]["model"],
        src_lang=cfg["translation"]["src_lang"],
        tgt_lang=cfg["translation"]["tgt_lang"],
        max_length=cfg["translation"]["max_length"],
    )
    save_segments(segments, work / "segments_th.json")

    # 6) Reference clips per speaker
    refs = voices.extract_references(
        vocals_path, turns, work / "refs",
        max_seconds=cfg["synthesis"]["reference_seconds"],
    )

    # 7) Synthesize Thai audio per segment (with cloning)
    segments = synthesize.synthesize_segments(
        segments, refs, work / "tts",
        base_tts=cfg["synthesis"]["base_tts"],
        voice_clone=cfg["synthesis"]["voice_clone"],
        language=cfg["synthesis"]["language"],
        speed=cfg["synthesis"]["speed"],
    )

    # 8) Time-stretch ให้พอดี segment เดิม
    segments = timing.fit_segments(
        segments,
        max_speedup=cfg["timing"]["max_speedup"],
        min_slowdown=cfg["timing"]["min_slowdown"],
        preserve_pitch=cfg["timing"]["preserve_pitch"],
    )
    save_segments(segments, work / "segments_final.json")

    # 9) Build full track + mix BGM
    duration = _probe_duration(video)
    dubbed_audio = mix.build_dubbed_track(
        segments, duration, work / "dubbed.wav",
        sr=cfg["audio"]["tts_sample_rate"],
        bgm_path=bgm_path,
    )

    # 10) Mux back into video
    out_video = audio_io.mux(video, dubbed_audio, Path(out_dir) / f"{name}.dub.mp4")
    log.info("✓ Dubbed video: %s", out_video)

    # 11) Optional lip-sync
    do_lipsync = cfg["lipsync"]["enabled"] if skip_lipsync is None else (not skip_lipsync)
    if do_lipsync:
        from . import lipsync as ls
        out_video = ls.lipsync(
            out_video, dubbed_audio,
            Path(out_dir) / f"{name}.lipsync.mp4",
            pads=tuple(cfg["lipsync"]["pads"]),
            resize_factor=cfg["lipsync"]["resize_factor"],
        )
        log.info("✓ Lip-synced video: %s", out_video)
    else:
        log.info("Skipping lip-sync (run on CUDA machine separately).")

    return out_video


def resume(video: str | Path, from_step: str,
           config_path: str | Path = "config.yaml") -> Path:
    """รันต่อจาก segment json ที่บันทึกไว้ — ใช้ตอน iterate

    from_step: 'translate' | 'synthesize' | 'mix'
    """
    setup_logging()
    cfg = yaml.safe_load(Path(config_path).read_text())
    name = Path(video).stem
    work = Path(cfg["paths"]["work_dir"]) / name

    if from_step == "translate":
        segments = load_segments(work / "segments_zh.json")
        segments = translate.translate_segments(segments, **{
            k: cfg["translation"][k] for k in
            ("model_name" if False else "src_lang", "tgt_lang", "max_length")
        })  # ปรับใช้ตามต้องการ
        save_segments(segments, work / "segments_th.json")
    # … (เพิ่ม branch อื่นตามใช้จริง)
    raise NotImplementedError("ลอง implement step ที่ต้องการเพิ่มตามจังหวะใช้งาน")
