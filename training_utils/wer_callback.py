import contextlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

# Shared with the offline eval so both score identically.
from eval_utils.text_norm import edit_distance, normalize_for_wer
from eval_utils.transcribe import transcribe_batch

BANDS: dict[str, tuple[float, float]] = {
    "low": (-float("inf"), 6.0),
    "mid": (8.0, 12.0),
    "high": (14.0, float("inf")),
}


def band_for(snr_db: float | None) -> str:
    if snr_db is None:
        return "clean"
    for name, (low, high) in BANDS.items():
        if low <= snr_db <= high:
            return name
    return "other"


_YOU_KNOW_RE = re.compile(r"\byou\s+know\b")


def conversational_drift_metrics(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> dict[str, float]:
    """Compute WER plus disfluency/bleed drift indicators on clean conversational audio.

    Tracks the exact three failure modes diagnosed in Tiro v3:
    - you_know_per_1k_words: erosion of Musci's disfluency suppression
    - adj_repeat_per_1k_words: verbatim stutter recovery ("our our", "and and")
    - short_clip_len_ratio: background headset bleed on <=5-word backchannels
    """
    errors = ref_words = hyp_words = 0
    you_know = adj_repeats = 0
    short_ref_words = short_hyp_words = 0

    for ref_text, hyp_text in zip(references, hypotheses, strict=True):
        ref_norm = normalize_for_wer(ref_text)
        ref_tokens = ref_norm.split()
        if not ref_tokens:
            continue
        hyp_norm = normalize_for_wer(hyp_text)
        hyp_tokens = hyp_norm.split()

        errors += edit_distance(ref_tokens, hyp_tokens)
        ref_words += len(ref_tokens)
        hyp_words += len(hyp_tokens)

        you_know += len(_YOU_KNOW_RE.findall(hyp_norm))
        adj_repeats += sum(1 for a, b in zip(hyp_tokens, hyp_tokens[1:]) if a == b)
        if len(ref_tokens) <= 5:
            short_ref_words += len(ref_tokens)
            short_hyp_words += len(hyp_tokens)

    if ref_words == 0:
        return {}

    metrics: dict[str, float] = {
        "wer": 100.0 * errors / ref_words,
        "length_ratio": hyp_words / ref_words,
        "you_know_per_1k_words": 1000.0 * you_know / ref_words,
        "adj_repeat_per_1k_words": 1000.0 * adj_repeats / ref_words,
    }
    if short_ref_words > 0:
        metrics["short_clip_len_ratio"] = short_hyp_words / short_ref_words
    return metrics


class BandWERCallback(TrainerCallback):
    """Log per-SNR-band WER (and optional clean conversational drift) at each eval step."""

    def __init__(
        self,
        dataset: Any,
        processor: Any,
        language: str,
        sample_rate: int,
        num_examples: int,
        batch_size: int,
        max_new_tokens: int,
        scene_cache: Path | None = None,
        conversational_dataset: Any = None,
        conversational_num_examples: int = 0,
        conversational_scene_cache: Path | None = None,
    ) -> None:
        self._dataset = dataset
        self._processor = processor
        self._language = language
        self._sample_rate = sample_rate
        self._num_examples = min(num_examples, len(dataset))
        self._batch_size = batch_size
        self._max_new_tokens = max_new_tokens
        # Scene construction is deterministic, so the same audio is scored every
        # step -- and across runs, which is why it is worth caching to disk.
        self._scenes = _load_or_render(dataset, self._num_examples, scene_cache)
        self._bands = [
            band_for(scene["metadata"].get("final_snr_db")) for scene in self._scenes
        ]
        self._conv_scenes: list[Any] = []
        if conversational_dataset is not None and conversational_num_examples > 0:
            conv_n = min(conversational_num_examples, len(conversational_dataset))
            self._conv_scenes = _load_or_render(
                conversational_dataset, conv_n, conversational_scene_cache
            )

    def _transcribe_scenes(
        self,
        model: Any,
        scenes: Sequence[Any],
        args: TrainingArguments | None = None,
    ) -> list[str]:
        was_training = model.training
        checkpointing = getattr(model, "is_gradient_checkpointing", False)
        if checkpointing:
            model.gradient_checkpointing_disable()
        model.eval()
        # With load_dtype="float32" and bf16=True, model.dtype is float32; match
        # the training/eval autocast dtype so generation doesn't run in slow fp32.
        if args is not None and getattr(args, "bf16", False):
            infer_dtype = torch.bfloat16
        elif args is not None and getattr(args, "fp16", False):
            infer_dtype = torch.float16
        else:
            infer_dtype = model.dtype
        autocast_ctx = (
            torch.autocast(model.device.type, dtype=infer_dtype)
            if infer_dtype in (torch.bfloat16, torch.float16)
            else contextlib.nullcontext()
        )
        try:
            hypotheses: list[str] = []
            with autocast_ctx:
                for start in range(0, len(scenes), self._batch_size):
                    hypotheses.extend(
                        transcribe_batch(
                            model=model,
                            processor=self._processor,
                            scenes=scenes[start : start + self._batch_size],
                            language=self._language,
                            sample_rate=self._sample_rate,
                            max_new_tokens=self._max_new_tokens,
                            device=model.device,
                            model_dtype=infer_dtype,
                        )
                    )
        finally:
            if checkpointing:
                model.gradient_checkpointing_enable()
            if was_training:
                model.train()
        return hypotheses

    def _transcribe(self, model: Any, args: TrainingArguments | None = None) -> list[str]:
        return self._transcribe_scenes(model, self._scenes, args=args)

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Score the untouched model so the trajectory has a zero point.

        Without this the first data point is whatever the first eval_steps
        interval lands on, and a run that only ever recovers toward baseline
        reads as one that improves. Skipped on checkpoint resume so step-00000
        predictions are never overwritten by a resumed checkpoint.
        """
        if state.global_step != 0:
            return
        self._report(kwargs["model"], step=0, output_dir=args.output_dir, args=args)

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        recorded: dict[str, float] = {}
        self._report(
            kwargs["model"],
            step=state.global_step,
            metrics=recorded,
            output_dir=args.output_dir,
            args=args,
        )
        if metrics is not None:
            metrics.update(recorded)
        # Trainer.evaluate logs metrics before invoking on_evaluate, so mirror
        # the new eval_wer_* keys into the matching log_history record so they
        # persist in trainer_state.json.
        if (
            recorded
            and state.log_history
            and state.log_history[-1].get("step") == state.global_step
            and any(k.startswith("eval_") for k in state.log_history[-1])
        ):
            state.log_history[-1].update(recorded)

    def _report(
        self,
        model: Any,
        step: int,
        metrics: dict[str, float] | None = None,
        output_dir: str | None = None,
        args: TrainingArguments | None = None,
    ) -> None:
        with torch.inference_mode():
            hypotheses = self._transcribe(model, args=args)

        errors: dict[str, int] = {}
        words: dict[str, int] = {}
        scored = catastrophic = punctuated = hypothesis_words = 0
        for band, scene, hypothesis in zip(self._bands, self._scenes, hypotheses, strict=True):
            reference = normalize_for_wer(scene["text"]).split()
            if not reference:
                continue
            hypothesis_tokens = normalize_for_wer(hypothesis).split()
            distance = edit_distance(reference, hypothesis_tokens)
            for key in (band, "all"):
                errors[key] = errors.get(key, 0) + distance
                words[key] = words.get(key, 0) + len(reference)
            scored += 1
            catastrophic += distance > len(reference)
            punctuated += any(c in ".,?!;:" for c in hypothesis)
            hypothesis_words += len(hypothesis_tokens)

        if output_dir is not None:
            self._dump(output_dir, step, hypotheses)

        print(f"\nband WER at step {step} ({self._num_examples} scenes):")
        for key in ("all", "low", "mid", "high", "other", "clean"):
            if words.get(key):
                wer = 100.0 * errors[key] / words[key]
                print(f"  {key:<6} n={words[key]:>6} words  WER={wer:6.2f}%")
                if metrics is not None:
                    metrics[f"eval_wer_{key}"] = wer

        # Drift the Whisper normalizer hides from WER.
        if scored and words.get("all"):
            rates = {
                "eval_catastrophic_rate": catastrophic / scored,
                "eval_punctuation_rate": punctuated / scored,
                "eval_length_ratio": hypothesis_words / words["all"],
            }
            print(f"  catastrophic {catastrophic}/{scored}  "
                  f"punct {100 * rates['eval_punctuation_rate']:.0f}%  "
                  f"len/ref {rates['eval_length_ratio']:.3f}")
            if metrics is not None:
                metrics.update(rates)

        if self._conv_scenes:
            self._report_conversational(
                model=model,
                step=step,
                metrics=metrics,
                output_dir=output_dir,
                args=args,
            )

    def _report_conversational(
        self,
        model: Any,
        step: int,
        metrics: dict[str, float] | None = None,
        output_dir: str | None = None,
        args: TrainingArguments | None = None,
    ) -> None:
        with torch.inference_mode():
            hypotheses = self._transcribe_scenes(model, self._conv_scenes, args=args)

        references = [scene["text"] for scene in self._conv_scenes]
        overall = conversational_drift_metrics(references, hypotheses)

        by_domain: dict[str, tuple[list[str], list[str]]] = {}
        for scene, hyp in zip(self._conv_scenes, hypotheses, strict=True):
            domain = str(scene["metadata"].get("domain", "conv"))
            refs_list, hyps_list = by_domain.setdefault(domain, ([], []))
            refs_list.append(scene["text"])
            hyps_list.append(hyp)

        if output_dir is not None:
            self._dump_conversational(output_dir, step, hypotheses)

        if overall:
            short_str = (
                f"  short_len/ref={overall['short_clip_len_ratio']:.3f}"
                if "short_clip_len_ratio" in overall
                else ""
            )
            print(
                f"clean conversational dev at step {step} ({len(self._conv_scenes)} clips): "
                f"WER={overall['wer']:.2f}%  "
                f"you_know/1k={overall['you_know_per_1k_words']:.2f}  "
                f"stutter/1k={overall['adj_repeat_per_1k_words']:.2f}"
                f"{short_str}"
            )
            if metrics is not None:
                metrics["eval_wer_conv_clean"] = overall["wer"]
                metrics["eval_conv_you_know_per_1k"] = overall["you_know_per_1k_words"]
                metrics["eval_conv_adj_repeat_per_1k"] = overall["adj_repeat_per_1k_words"]
                if "short_clip_len_ratio" in overall:
                    metrics["eval_conv_short_clip_len_ratio"] = overall["short_clip_len_ratio"]

        for domain in sorted(by_domain):
            d_metrics = conversational_drift_metrics(*by_domain[domain])
            if not d_metrics:
                continue
            short = d_metrics.get("short_clip_len_ratio")
            print(
                f"  {domain:<16} n={len(by_domain[domain][0]):>4} clips  "
                f"WER={d_metrics['wer']:6.2f}%  "
                f"you_know/1k={d_metrics['you_know_per_1k_words']:.2f}  "
                f"stutter/1k={d_metrics['adj_repeat_per_1k_words']:.2f}"
                + (f"  short_len/ref={short:.3f}" if short is not None else "")
            )
            if metrics is not None:
                safe_domain = re.sub(r"[^a-zA-Z0-9_]+", "_", domain).strip("_")
                metrics[f"eval_wer_conv_{safe_domain}"] = d_metrics["wer"]
                # The counts, not WER, are the regression check: AMI references are
                # verbatim (reward stutters) while VoxPopuli/SPGI are cleaned
                # (penalise them), so WER moves in opposite directions by domain.
                # Compare each against the step-0 (untouched Musci) value.
                metrics[f"eval_conv_{safe_domain}_you_know_per_1k"] = d_metrics["you_know_per_1k_words"]
                metrics[f"eval_conv_{safe_domain}_adj_repeat_per_1k"] = d_metrics["adj_repeat_per_1k_words"]
                if "short_clip_len_ratio" in d_metrics:
                    metrics[f"eval_conv_{safe_domain}_short_clip_len_ratio"] = d_metrics["short_clip_len_ratio"]

    def _dump_conversational(
        self, output_dir: str, step: int, hypotheses: list[str]
    ) -> None:
        directory = Path(output_dir) / "band_wer"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"conv-step-{step:05d}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for scene, hypothesis in zip(self._conv_scenes, hypotheses, strict=True):
                handle.write(
                    json.dumps(
                        {
                            "domain": scene["metadata"].get("domain", "conv"),
                            "reference": scene["text"],
                            "hypothesis": hypothesis,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def _dump(self, output_dir: str, step: int, hypotheses: list[str]) -> None:
        """Keep every transcript, so a WER change can be traced to what changed.

        The number alone cannot distinguish a model that mishears from one that
        starts repeating, truncating, or writing in a different register.
        """
        directory = Path(output_dir) / "band_wer"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"step-{step:05d}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for band, scene, hypothesis in zip(
                self._bands, self._scenes, hypotheses, strict=True
            ):
                handle.write(
                    json.dumps(
                        {
                            "band": band,
                            "final_snr_db": scene["metadata"].get("final_snr_db"),
                            "reference": scene["text"],
                            "hypothesis": hypothesis,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )


def _load_or_render(
    dataset: Any,
    num_examples: int,
    cache_path: Path | None,
) -> list[Any]:
    if cache_path is not None and cache_path.exists():
        blob = np.load(cache_path, allow_pickle=False)
        records = json.loads(str(blob["meta"]))
        print(f"Reusing {len(records)} cached validation scenes from {cache_path}")
        return [
            {
                "audio": blob[f"audio_{index}"],
                "text": record["text"],
                "metadata": record["metadata"],
            }
            for index, record in enumerate(records)
        ]

    scenes = [dataset[index] for index in range(num_examples)]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            f"audio_{index}": np.asarray(scene["audio"], dtype=np.float32)
            for index, scene in enumerate(scenes)
        }
        arrays["meta"] = np.array(
            json.dumps(
                [
                    {"text": scene["text"], "metadata": scene["metadata"]}
                    for scene in scenes
                ]
            )
        )
        # Write then rename so an interrupted run never leaves a half file behind.
        # np.savez appends .npz unless handed an open file, which would defeat
        # the rename, so pass the handle rather than the path.
        temporary = cache_path.with_name(cache_path.name + ".tmp")
        with temporary.open("wb") as handle:
            np.savez(handle, **arrays)
        temporary.replace(cache_path)
        print(f"Cached {len(scenes)} validation scenes to {cache_path}")

    return scenes
