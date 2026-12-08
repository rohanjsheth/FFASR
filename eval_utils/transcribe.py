"""Greedy transcription shared by the offline eval and the training callback."""

from typing import TYPE_CHECKING, Any, Sequence

import torch

if TYPE_CHECKING:
    from data_utils.data_utils import RenderedScene


def _prepare_inputs(
    processor: Any, audios: list[Any], language: str, sample_rate: int
) -> tuple[Any, int, list[int] | None]:
    """Processor inputs, decoder-prompt length, and (Cohere only) the audio index of each row.

    Cohere splits audio over 30 s into chunks, one generated row per chunk; the third value maps
    rows back to their audio so the chunk transcripts can be joined. Qwen3-ASR returns None.
    """
    from training_utils.model_family import COHERE_ASR_V2, cohere_language_code, processor_family

    if processor_family(processor) == COHERE_ASR_V2:
        inputs = processor.apply_transcription_request(
            audio=audios,
            language=cohere_language_code(language),
            processor_kwargs={"sampling_rate": sample_rate},
        )
        chunk_index = inputs.pop("audio_chunk_index")
        return inputs, inputs["decoder_input_ids"].shape[1], [sample for sample, _ in chunk_index]
    inputs = processor.apply_transcription_request(
        audio=audios,
        language=language,
        processor_kwargs={"sampling_rate": sample_rate},
    )
    return inputs, inputs["input_ids"].shape[1], None


def _decode_rows(processor: Any, generated: Any) -> list[str]:
    from training_utils.model_family import COHERE_ASR_V2, processor_family

    decoded = processor.batch_decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    if processor_family(processor) == COHERE_ASR_V2:
        return [text.strip() for text in decoded]
    return [str(processor.extract_transcription(text)) for text in decoded]


def _join_rows(rows: list[Any], row_audio: list[int] | None, join: Any) -> list[Any]:
    """Merge per-chunk rows into one value per audio, in order; identity without chunking."""
    if row_audio is None:
        return rows
    merged: dict[int, list[Any]] = {}
    for audio, row in zip(row_audio, rows, strict=True):
        merged.setdefault(audio, []).append(row)
    return [join(merged[audio]) for audio in sorted(merged)]


def transcribe_batch(
    model: Any,
    processor: Any,
    scenes: Sequence["RenderedScene"],
    language: str,
    sample_rate: int,
    max_new_tokens: int,
    device: Any,
    model_dtype: Any,
    *,
    num_beams: int = 1,
    no_repeat_ngram_size: int = 0,
) -> list[str]:
    processor_inputs, prompt_length, row_audio = _prepare_inputs(
        processor, [scene["audio"] for scene in scenes], language, sample_rate
    )
    processor_inputs = processor_inputs.to(device, model_dtype)

    gen_kwargs: dict[str, Any] = {
        "do_sample": False,
        "num_beams": num_beams,
        "max_new_tokens": max_new_tokens,
        "use_cache": True,
    }
    if no_repeat_ngram_size > 0:
        gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size

    with torch.inference_mode():
        output_ids = model.generate(**processor_inputs, **gen_kwargs)

    texts = _decode_rows(processor, output_ids[:, prompt_length:])
    return _join_rows(texts, row_audio, lambda parts: " ".join(p for p in parts if p))


def transcribe_with_scores(
    model: Any, processor: Any, scenes: Sequence[Any], language: str,
    sample_rate: int, max_new_tokens: int, device: Any, model_dtype: Any,
    *,
    num_beams: int = 1,
    no_repeat_ngram_size: int = 0,
) -> list[dict[str, Any]]:
    """Decode a batch, returning per-utterance confidence alongside the text.

    Per-token logprobs and entropies are computed when num_beams == 1; under
    beam search (num_beams > 1), per-step score tensors are skipped and score
    fields default to 0.0 while token counts and hypotheses are still returned.
    """
    inputs, prompt_length, row_audio = _prepare_inputs(
        processor, [scene["audio"] for scene in scenes], language, sample_rate
    )
    inputs = inputs.to(device, model_dtype)

    gen_kwargs: dict[str, Any] = {
        "do_sample": False,
        "num_beams": num_beams,
        "max_new_tokens": max_new_tokens,
        "use_cache": True,
        "return_dict_in_generate": True,
    }
    if num_beams == 1:
        gen_kwargs["output_scores"] = True
    if no_repeat_ngram_size > 0:
        gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size

    with torch.inference_mode():
        output = model.generate(**inputs, **gen_kwargs)

    generated = output.sequences[:, prompt_length:]
    eos_ids = {int(i) for i in ([model.generation_config.eos_token_id]
               if isinstance(model.generation_config.eos_token_id, int)
               else model.generation_config.eos_token_id or [])}
    pad_id = model.generation_config.pad_token_id

    # Stop counting at the first EOS; the rest is padding.
    batch_size = generated.shape[0]
    token_logprobs: list[list[float]] = [[] for _ in range(batch_size)]
    token_entropy: list[list[float]] = [[] for _ in range(batch_size)]
    token_counts = [0 for _ in range(batch_size)]

    if num_beams == 1 and getattr(output, "scores", None):
        live = torch.ones(batch_size, dtype=torch.bool, device=generated.device)
        for step, step_scores in enumerate(output.scores):
            logprobs = torch.log_softmax(step_scores.float(), dim=-1)
            probs = logprobs.exp()
            # Guard 0.0 * -inf = NaN when a logits processor masks tokens to -inf.
            entropy = -torch.where(probs > 0, probs * logprobs, 0.0).sum(-1)
            chosen = generated[:, step]
            picked = logprobs.gather(1, chosen.unsqueeze(1)).squeeze(1)
            for row in range(batch_size):
                if not live[row]:
                    continue
                token_logprobs[row].append(float(picked[row]))
                token_entropy[row].append(float(entropy[row]))
                token_counts[row] += 1
                token = int(chosen[row])
                if token in eos_ids or (pad_id is not None and token == pad_id):
                    live[row] = False
    else:
        for row in range(batch_size):
            count = 0
            for token in generated[row].tolist():
                count += 1
                if token in eos_ids or (pad_id is not None and token == pad_id):
                    break
            token_counts[row] = count

    decoded = _decode_rows(processor, generated)
    rows = list(zip(decoded, token_counts, token_logprobs, token_entropy, strict=True))

    def join(parts: list[tuple[str, int, list[float], list[float]]]) -> tuple[str, int, list[float], list[float]]:
        return (
            " ".join(text for text, *_ in parts if text),
            sum(count for _, count, *_ in parts),
            [x for _, _, lp, _ in parts for x in lp],
            [x for *_, ent in parts for x in ent],
        )

    results = []
    for text, count, lp, ent in _join_rows(rows, row_audio, join):
        results.append({
            "hypothesis": text,
            "tokens": count,
            "avg_logprob": sum(lp) / len(lp) if lp else 0.0,
            "min_logprob": min(lp) if lp else 0.0,
            "mean_entropy": sum(ent) / len(ent) if ent else 0.0,
            "max_entropy": max(ent) if ent else 0.0,
        })
    return results
