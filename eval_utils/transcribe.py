"""Greedy transcription shared by the offline eval and the training callback."""

from typing import TYPE_CHECKING, Any, Sequence

import torch

if TYPE_CHECKING:
    from data_utils.data_utils import RenderedScene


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
    processor_inputs = processor.apply_transcription_request(
        audio=[scene["audio"] for scene in scenes],
        language=language,
        processor_kwargs={"sampling_rate": sample_rate},
    )
    prompt_length = processor_inputs["input_ids"].shape[1]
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

    generated_ids = [output[prompt_length:] for output in output_ids]
    decoded = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return [str(processor.extract_transcription(text)) for text in decoded]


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
    inputs = processor.apply_transcription_request(
        audio=[scene["audio"] for scene in scenes],
        language=language,
        processor_kwargs={"sampling_rate": sample_rate},
    )
    prompt_length = inputs["input_ids"].shape[1]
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

    decoded = processor.batch_decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    results = []
    for row, text in enumerate(decoded):
        lp, ent = token_logprobs[row], token_entropy[row]
        results.append({
            "hypothesis": str(processor.extract_transcription(text)),
            "tokens": token_counts[row],
            "avg_logprob": sum(lp) / len(lp) if lp else 0.0,
            "min_logprob": min(lp) if lp else 0.0,
            "mean_entropy": sum(ent) / len(ent) if ent else 0.0,
            "max_entropy": max(ent) if ent else 0.0,
        })
    return results
