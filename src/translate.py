"""แปลจีน → ไทย ด้วย NLLB-200 (รัน local)

หมายเหตุ license: NLLB-200 = CC-BY-NC-4.0 (non-commercial)
ถ้าจะใช้เชิงพาณิชย์ ต้องเปลี่ยนเป็น model อื่น เช่น Qwen2.5-translate, MarianMT chained zh→en→th
"""
from __future__ import annotations

import logging

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .utils import Segment, pick_device

log = logging.getLogger(__name__)


class Translator:
    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M",
                 src_lang: str = "zho_Hans", tgt_lang: str = "tha_Thai",
                 device: str = "auto", max_length: int = 256):
        self.device = pick_device(device)
        log.info("Loading NLLB %s on %s", model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang=src_lang)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.tgt_lang = tgt_lang
        self.max_length = max_length

    def __call__(self, text: str) -> str:
        if not text.strip():
            return ""
        enc = self.tokenizer(text, return_tensors="pt", truncation=True,
                             max_length=self.max_length).to(self.device)
        forced_bos = self.tokenizer.convert_tokens_to_ids(self.tgt_lang)
        out_ids = self.model.generate(
            **enc, forced_bos_token_id=forced_bos,
            max_length=self.max_length, num_beams=4,
        )
        return self.tokenizer.batch_decode(out_ids, skip_special_tokens=True)[0]


def translate_segments(segments: list[Segment], **kw) -> list[Segment]:
    tr = Translator(**kw)
    for s in segments:
        s.text_tgt = tr(s.text_src)
        log.debug("[%s] %s → %s", s.speaker, s.text_src, s.text_tgt)
    return segments
