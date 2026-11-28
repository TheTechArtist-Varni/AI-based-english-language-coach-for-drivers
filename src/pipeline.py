
import tempfile
from pathlib import Path

import whisper
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from config import LANGUAGES, ENGLISH_NLLB, NLLB_MODEL

_whisper_model = None
_translation_tokenizer = None
_translation_model = None


def load_whisper():

    global _whisper_model

    if _whisper_model is None:
        _whisper_model = whisper.load_model("base")

    return _whisper_model


def transcribe_audio(
    audio_bytes: bytes,
    filename="recording.wav",
    language=None
):

    suffix = Path(filename).suffix or ".wav"

    with tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False
    ) as tmp:

        tmp.write(audio_bytes)
        temp_path = tmp.name

    try:

        result = load_whisper().transcribe(
            temp_path,
            fp16=False,
            language=language
        )

        return (
            result["text"].strip(),
            result.get("language", "")
        )

    finally:
        Path(temp_path).unlink(missing_ok=True)


def load_translation_model():

    global _translation_tokenizer, _translation_model

    if _translation_model is None:

        _translation_tokenizer = (
            AutoTokenizer.from_pretrained(NLLB_MODEL)
        )

        _translation_model = (
            AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL)
        )

        _translation_model.eval()

    return _translation_tokenizer, _translation_model


def translate_to_english(text, source_language):

    if not text.strip():
        return ""

    if source_language not in LANGUAGES:
        raise ValueError(
            f"Unsupported source language: {source_language}"
        )

    tokenizer, model = load_translation_model()

    tokenizer.src_lang = LANGUAGES[source_language]["nllb"]

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():

        generated = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(
                ENGLISH_NLLB
            ),
            max_length=160,
            num_beams=4
        )

    return tokenizer.batch_decode(
        generated,
        skip_special_tokens=True
    )[0]


def translate_text_to_english(text, source_language):
    return translate_to_english(text, source_language)
