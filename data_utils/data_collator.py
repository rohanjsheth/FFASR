from __future__ import annotations

import unicodedata
from typing import TYPE_CHECKING, Any

import torch

from data_utils.data_utils import RenderedScene

if TYPE_CHECKING:
    from audio_utils.audio_types import FloatArray
    from torch import Tensor
    from transformers import BatchFeature, Qwen3ASRProcessor
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase


# Whisper's normalizer expands currency/percent symbols into words ("dollars",
# "percent"), so keep them supervised even when punctuation masking is enabled.
_NORMALIZER_EXPANDED = frozenset("$%")


def punctuation_token_ids(tokenizer: PreTrainedTokenizerBase) -> Tensor:
    special = set(tokenizer.all_special_ids)
    ids = [
        token_id
        for token, token_id in tokenizer.get_vocab().items()
        if token_id not in special
        and (text := tokenizer.convert_tokens_to_string([token]).strip())
        and not any(char in _NORMALIZER_EXPANDED for char in text)
        and all(unicodedata.category(char)[0] in ("P", "S") for char in text)
    ]
    return torch.tensor(sorted(ids), dtype=torch.long)


class Qwen3ASRDataCollator:
    def __init__(
        self,
        processor: Qwen3ASRProcessor,
        sample_rate: int,
        language: str,
        mask_punctuation: bool = True,
    ) -> None:
        self._processor = processor
        self._sample_rate = sample_rate
        self._language = language
        self._asr_text_id = processor.tokenizer.convert_tokens_to_ids("<asr_text>")
        self._eos_token_id = processor.tokenizer.eos_token_id
        self._mask_punctuation = mask_punctuation
        self._punctuation_ids = punctuation_token_ids(processor.tokenizer)

    def __call__(self, features: list[RenderedScene]) -> BatchFeature:
        if not features:
            raise ValueError("Cannot collate an empty batch")

        texts = [render["text"] for render in features]
        batch = self._encode([render["audio"] for render in features], texts)

        if "teacher_audio" in features[0]:
            teacher = self._encode([render["teacher_audio"] for render in features], texts)
            for key, value in teacher.items():
                batch[f"teacher_{key}"] = value

        return batch

    def _encode(self, audios: list[FloatArray], texts: list[str]) -> BatchFeature:
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "audio",
                            "audio": audio,
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": f"language {self._language}<asr_text>{text}",
                        }
                    ],
                },
            ]
            for audio, text in zip(audios, texts, strict=True)
        ]

        batch = self._processor.apply_chat_template(
            conversations,
            tokenize=True,
            return_dict=True,
            processor_kwargs={
                "output_labels": True,
                "sampling_rate": self._sample_rate,
            },
        )

        for input_ids, labels in zip(batch["input_ids"], batch["labels"], strict=True):
            # Use the first <asr_text> marker so a literal occurrence inside a
            # transcript cannot mask the preceding words.
            boundary = (input_ids == self._asr_text_id).nonzero()[0].item()
            labels[: boundary + 1] = -100
            # Mask any chat-template tokens emitted after <|im_end|> (e.g. trailing "\n")
            # while keeping <|im_end|> itself supervised.
            if self._eos_token_id is not None:
                eos_positions = (input_ids[boundary + 1 :] == self._eos_token_id).nonzero()
                if eos_positions.numel() > 0:
                    eos_index = boundary + 1 + eos_positions[0].item()
                    labels[eos_index + 1 :] = -100

        if self._mask_punctuation:
            labels = batch["labels"]
            labels[torch.isin(labels, self._punctuation_ids)] = -100

        return batch


# Cohere's processor splits audio over 30 s into chunks, and chunked audio can't carry labels.
# Scenes run past their source clip by the reverb tail, so a <=30 s clip can render longer;
# the tail is cut (the speech itself is filtered to fit by max_duration_seconds).
COHERE_MAX_TRAIN_SECONDS = 30.0


class CohereASRDataCollator:
    """Cohere Transcribe 2 batches: log-mel features + decoder prompt with the transcript.

    Labels come from the processor already shifted against `decoder_input_ids`, so position i
    of the logits scores labels[i]; only the transcript and its <|endoftext|> are supervised.
    """

    def __init__(
        self,
        processor: Any,
        sample_rate: int,
        language: str,
        mask_punctuation: bool = False,
        transcript_mode: str = "verbatim",
    ) -> None:
        from training_utils.model_family import cohere_language_code

        self._processor = processor
        self._sample_rate = sample_rate
        self._language = cohere_language_code(language)
        self._transcript_mode = transcript_mode
        self._mask_punctuation = mask_punctuation
        self._punctuation_ids = punctuation_token_ids(processor.tokenizer)
        self._max_samples = int(COHERE_MAX_TRAIN_SECONDS * sample_rate)

    def __call__(self, features: list[RenderedScene]) -> BatchFeature:
        if not features:
            raise ValueError("Cannot collate an empty batch")

        texts = [render["text"] for render in features]
        batch = self._encode([render["audio"] for render in features], texts)

        if "teacher_audio" in features[0]:
            teacher = self._encode([render["teacher_audio"] for render in features], texts)
            for key, value in teacher.items():
                batch[f"teacher_{key}"] = value

        return batch

    def _encode(self, audios: list[FloatArray], texts: list[str]) -> BatchFeature:
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": audio[: self._max_samples]},
                        {
                            "type": "text",
                            "language": self._language,
                            "transcript_mode": self._transcript_mode,
                        },
                    ],
                },
                {"role": "assistant", "content": text},
            ]
            for audio, text in zip(audios, texts, strict=True)
        ]
        batch = self._processor.apply_chat_template(
            conversations,
            tokenize=True,
            return_dict=True,
            processor_kwargs={"output_labels": True, "sampling_rate": self._sample_rate},
        )
        # A list of (sample, chunk) pairs for long-audio decoding; the model takes tensors only.
        batch.pop("audio_chunk_index", None)
        if self._mask_punctuation:
            labels = batch["labels"]
            labels[torch.isin(labels, self._punctuation_ids)] = -100
        return batch
