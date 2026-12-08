"""Per-family model loading, so the training stack runs on Qwen3-ASR (Musci) or Cohere Transcribe 2.

Both families train the same way: the decoder is frozen and only the audio side moves (Qwen3-ASR:
audio tower + projector; Cohere: FastConformer encoder + projector), with a frozen copy as the
dry-audio teacher.
"""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoConfig

QWEN3_ASR = "qwen3_asr"
COHERE_ASR_V2 = "cohere_asr_v2"
FAMILIES = (QWEN3_ASR, COHERE_ASR_V2)

# Cohere's decoder prompt takes ISO codes; the configs name the language as Qwen3-ASR does.
_COHERE_LANGUAGE_CODES = {
    "arabic": "ar", "chinese": "zh", "dutch": "nl", "english": "en", "french": "fr",
    "german": "de", "greek": "el", "italian": "it", "japanese": "ja", "korean": "ko",
    "polish": "pl", "portuguese": "pt", "spanish": "es", "vietnamese": "vi",
}


def model_family(model_id: str, cache_dir: str | None = None, revision: str | None = None) -> str:
    family = AutoConfig.from_pretrained(model_id, cache_dir=cache_dir, revision=revision).model_type
    if family not in FAMILIES:
        raise ValueError(f"Unsupported model_type {family!r} for {model_id}; expected one of {FAMILIES}")
    return family


def processor_family(processor: Any) -> str:
    # Anything that isn't Cohere's processor takes the Qwen3-ASR path (including test doubles).
    return COHERE_ASR_V2 if type(processor).__name__.startswith("CohereAsrV2") else QWEN3_ASR


def cohere_language_code(language: str) -> str:
    code = _COHERE_LANGUAGE_CODES.get(language.strip().lower(), language.strip().lower())
    if code not in _COHERE_LANGUAGE_CODES.values():
        raise ValueError(f"Cohere Transcribe 2 does not support language {language!r}")
    return code


def _model_class(family: str) -> Any:
    if family == COHERE_ASR_V2:
        from transformers import CohereAsrV2ForConditionalGeneration

        return CohereAsrV2ForConditionalGeneration
    from transformers import Qwen3ASRForConditionalGeneration

    return Qwen3ASRForConditionalGeneration


def load_model(
    model_id: str, cache_dir: str, dtype: torch.dtype, revision: str | None = None
) -> torch.nn.Module:
    family = model_family(model_id, cache_dir, revision)
    return _model_class(family).from_pretrained(
        model_id, cache_dir=cache_dir, dtype=dtype, low_cpu_mem_usage=True, revision=revision
    )


def trainable_audio_modules(model: torch.nn.Module) -> list[torch.nn.Module]:
    """The audio side of the model: the only part that trains."""
    inner = model.model
    if model.config.model_type == COHERE_ASR_V2:
        return [inner.encoder, inner.multi_modal_projector]
    return [inner.audio_tower, inner.multi_modal_projector]


def build_student(model_id: str, cache_dir: str, dtype: torch.dtype) -> torch.nn.Module:
    model = load_model(model_id, cache_dir, dtype)
    model.requires_grad_(False)
    for module in trainable_audio_modules(model):
        module.requires_grad_(True)
    model.config.use_cache = False
    return model


def build_teacher(model_id: str, cache_dir: str, dtype: torch.dtype) -> torch.nn.Module:
    teacher = load_model(model_id, cache_dir, dtype)
    teacher.requires_grad_(False)
    teacher.config.use_cache = False
    return teacher.eval()


def build_collator(
    processor: Any, sample_rate: int, language: str, mask_punctuation: bool
) -> Any:
    from data_utils.data_collator import CohereASRDataCollator, Qwen3ASRDataCollator

    if processor_family(processor) == COHERE_ASR_V2:
        return CohereASRDataCollator(
            processor=processor,
            sample_rate=sample_rate,
            language=language,
            mask_punctuation=mask_punctuation,
        )
    return Qwen3ASRDataCollator(
        processor=processor,
        sample_rate=sample_rate,
        language=language,
        mask_punctuation=mask_punctuation,
    )
