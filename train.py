import argparse
import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any, Sequence

import torch
from datasets import Audio, Dataset, concatenate_datasets, load_dataset
from transformers import (
    AutoProcessor,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

from data_utils.SceneDataset import SceneDataset
from data_utils.data_utils import audio_duration_seconds, render_clean_scene
from data_utils.parquet_pool import ConcatPool, ParquetAudioPool
from data_utils.room_folds import FOLDS
from training_utils.distill_trainer import DistillTrainer
from training_utils.epoch_callback import SceneEpochCallback
from training_utils.eval_schedule import EvalScheduleCallback
from training_utils.model_family import build_collator, build_student, build_teacher
from training_utils.wer_callback import BandWERCallback

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "train.toml"
LOAD_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--fold", type=int, choices=tuple(FOLDS), default=1)
    return parser.parse_args(argv)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as config_file:
        return tomllib.load(config_file)


class CleanSceneListDataset:
    """Deterministic clean-audio view over a speech parquet for callback evaluation."""

    def __init__(self, speech_ds: Dataset, sample_rate: int) -> None:
        self._speech_ds = speech_ds
        self._sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self._speech_ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        scene = render_clean_scene(idx, self._speech_ds, self._sample_rate)
        row = self._speech_ds[idx]
        if "domain" in row and row["domain"] is not None:
            scene["metadata"]["domain"] = str(row["domain"])
        return scene


def load_clean_parquet(
    parquet_pattern: str,
    text_column: str,
    min_seconds: float,
    max_chars: int,
    cache_dir: str,
) -> Dataset:
    speech_ds = load_dataset(
        "parquet",
        data_files=parquet_pattern,
        split="train",
        cache_dir=cache_dir,
    ).cast_column("audio", Audio(decode=False))
    if text_column != "text" and text_column in speech_ds.column_names:
        speech_ds = speech_ds.rename_column(text_column, "text")

    def keep(audio: dict[str, Any], text: str) -> bool:
        if audio_duration_seconds(audio) < min_seconds:
            return False
        return bool(text) and len(text) <= max_chars and "\t" not in text and "\n" not in text

    return speech_ds.filter(keep, input_columns=["audio", "text"], num_proc=8)


def conversational_cache_path(
    cache_dir: str,
    parquet_path: str,
    sample_rate: int,
    seed: int,
    num_examples: int,
    text_column: str = "text_normalized",
    min_duration_seconds: float = 0.2,
    max_transcript_chars: int = 1000,
) -> Path:
    # Every input that changes which clips or which text get cached belongs here,
    # or editing it silently reuses the stale scenes.
    payload = {
        "conversational_validation_parquet": parquet_path,
        "sample_rate": sample_rate,
        "seed": seed,
        "num_examples": num_examples,
        "text_column": text_column,
        "min_duration_seconds": min_duration_seconds,
        "max_transcript_chars": max_transcript_chars,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return Path(cache_dir) / f"conv-val-seed{seed}-n{num_examples}-{digest}.npz"


def load_speech_splits(
    dataset_config: dict[str, Any],
    validation_config: dict[str, Any],
    cache_dir: str,
) -> tuple[Dataset, Dataset]:
    text_column = dataset_config["text_column"]
    min_seconds = dataset_config["min_duration_seconds"]
    # Optional: Cohere Transcribe 2 can't train on audio over 30 s, and scenes add a reverb tail.
    max_seconds = dataset_config.get("max_duration_seconds")
    max_chars = dataset_config.get("max_transcript_chars", 1000)

    def prepare(parquet_pattern: str) -> Dataset:
        speech_ds = load_dataset(
            "parquet",
            data_files=parquet_pattern,
            split="train",
            cache_dir=cache_dir,
        ).cast_column("audio", Audio(decode=False))
        if text_column != "text":
            speech_ds = speech_ds.rename_column(text_column, "text")
        # Header read only, no decode; datasets caches the result.
        # A mangled transcript -- thousands of characters of raw TSV from a bad
        # manifest parse -- blows the fp32 logits cast. 20 such rows OOM'd a run.
        def keep(audio: dict[str, Any], text: str) -> bool:
            duration = audio_duration_seconds(audio)
            if duration < min_seconds or (max_seconds is not None and duration > max_seconds):
                return False
            return len(text) <= max_chars and "\t" not in text and "\n" not in text

        return speech_ds.filter(keep, input_columns=["audio", "text"], num_proc=8)

    train_ds = prepare(dataset_config["speech_train_parquet"])
    validation_ds = prepare(dataset_config["speech_validation_parquet"])
    validation_ds = validation_ds.shuffle(seed=validation_config["seed"]).select(
        range(validation_config["num_examples"])
    )

    return train_ds, validation_ds


def load_noise(dataset_config: dict[str, Any], cache_dir: str) -> Dataset:
    return load_dataset(
        dataset_config["noise_id"],
        split=dataset_config["noise_split"],
        cache_dir=cache_dir,
    ).cast_column("audio", Audio(decode=False))


def load_training_noise(
    dataset_config: dict[str, Any], cache_dir: str, musan_noise: Dataset
) -> Dataset:
    """MUSAN noise plus the extra v5 pools (DNS5, music, babble), each row tagged by `source`.

    Validation keeps plain `noise_id`, so dev scenes stay identical to earlier runs.
    """
    extra = dataset_config.get("extra_noise_parquet")
    if not extra:
        return musan_noise
    base = musan_noise.select_columns(["audio"])
    base = base.add_column("source", ["musan_noise"] * len(base))
    if extra.startswith("hf://"):
        extra_ds = load_dataset("parquet", data_files=extra, split="train", cache_dir=cache_dir)
        extra_ds = extra_ds.select_columns(["audio", "source"]).cast_column("audio", Audio(decode=False))
        return concatenate_datasets([base, extra_ds])
    # Local files are read a row group at a time: load_dataset would copy the whole
    # pool into an arrow cache first, with memory and disk growing with its size.
    return ConcatPool([base, ParquetAudioPool(extra)])


def load_rir_folds(
    dataset_config: dict[str, Any],
    fold: int,
    cache_dir: str,
) -> tuple[Dataset, Dataset]:
    def load(path: str) -> Dataset:
        return load_dataset(
            "parquet", data_files=path, split="train", cache_dir=cache_dir
        ).cast_column("audio", Audio(decode=False))

    validation_ds = load(dataset_config["rir_parquet"])

    # A separate training corpus makes every rir_parquet room unseen already.
    train_parquet = dataset_config.get("train_rir_parquet")
    if train_parquet:
        return load(train_parquet), validation_ds

    train_rooms, validation_rooms = FOLDS[fold]
    # input_columns keeps the filter from reading every RIR waveform off disk.
    return (
        validation_ds.filter(lambda room: room in train_rooms, input_columns="Room"),
        validation_ds.filter(lambda room: room in validation_rooms, input_columns="Room"),
    )


def resolve_load_dtype(load_dtype_name: str) -> torch.dtype:
    if load_dtype_name not in LOAD_DTYPES:
        raise ValueError(
            f"Unknown load_dtype {load_dtype_name!r}, expected one of "
            f"{sorted(LOAD_DTYPES)}"
        )

    model_dtype = LOAD_DTYPES[load_dtype_name]
    if model_dtype is not torch.float32:
        print(
            f"Warning: weights stored as {load_dtype_name}, so the optimizer updates "
            "low-precision parameters with no float32 master copy."
        )
    return model_dtype


def resolve_teacher_dtype(
    training_config: dict[str, Any],
    model_dtype: torch.dtype,
) -> torch.dtype:
    if training_config.get("bf16", False):
        return torch.bfloat16
    if training_config.get("fp16", False):
        return torch.float16
    return model_dtype


def validation_cache_path(
    cache_dir: str,
    fold: int,
    dataset_config: dict[str, Any],
    scene_config: dict[str, Any],
    validation_config: dict[str, Any],
) -> Path:
    fingerprint_payload = {
        "fold": fold,
        "speech_validation_parquet": dataset_config["speech_validation_parquet"],
        "rir_parquet": dataset_config["rir_parquet"],
        "train_rir_parquet": dataset_config.get("train_rir_parquet"),
        "noise_id": dataset_config["noise_id"],
        "noise_split": dataset_config["noise_split"],
        "min_duration_seconds": dataset_config["min_duration_seconds"],
        "max_transcript_chars": dataset_config.get("max_transcript_chars", 1000),
        "sample_rate": scene_config["sample_rate"],
        "number_of_noises": scene_config["number_of_noises"],
        "clean_probability": validation_config["clean_probability"],
        "seed": validation_config["seed"],
        "num_examples": validation_config["num_examples"],
        "wer_examples": validation_config["wer_examples"],
    }
    digest = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    return Path(cache_dir) / (
        f"val-scenes-fold{fold}"
        f"-seed{validation_config['seed']}"
        f"-n{validation_config['wer_examples']}"
        f"-{digest}.npz"
    )


def build_train_scene_dataset(
    config: dict[str, Any],
    train_speech_ds: Dataset,
    train_noise_ds: Any,
    train_rir_ds: Dataset,
    clean_anchor_ds: Dataset | None,
) -> SceneDataset:
    """The training scene stream; shared with scripts/sweep_batch_size.py."""
    scene_config = config["scene"]
    objective_config = config.get("objective", {})
    return SceneDataset(
        speech_ds=train_speech_ds,
        noise_ds=train_noise_ds,
        rir_ds=train_rir_ds,
        base_seed=scene_config["base_seed"],
        sample_rate=scene_config["sample_rate"],
        number_of_noises=scene_config["number_of_noises"],
        clean_probability=scene_config["clean_probability"],
        teacher=objective_config.get("distill", False),
        teacher_mode=objective_config.get("teacher_mode", "reverb"),
        snr_bands=scene_config.get("snr_bands"),
        full_noise_offset=scene_config.get("full_noise_offset", False),
        moving_probability=scene_config.get("moving_probability", 0.0),
        clamp_intermittent_noise=scene_config.get("clamp_intermittent_noise", False),
        clean_anchor_ds=clean_anchor_ds,
        clean_anchor_probability=scene_config.get("clean_anchor_probability", 0.0),
        clip_probability=scene_config.get("clip_probability", 0.0),
        band_limit_probability=scene_config.get("band_limit_probability", 0.0),
        noise_source_weights=scene_config.get("noise_source_weights"),
    )


def load_clean_anchors(dataset_config: dict[str, Any], cache_dir: str) -> Dataset | None:
    clean_anchor_parquet = dataset_config.get("clean_anchor_parquet")
    if not clean_anchor_parquet:
        return None
    return load_clean_parquet(
        parquet_pattern=clean_anchor_parquet,
        text_column=dataset_config["text_column"],
        min_seconds=dataset_config.get("clean_anchor_min_duration_seconds", 0.5),
        max_chars=dataset_config.get("max_transcript_chars", 1000),
        cache_dir=cache_dir,
    )


def eval_schedule_callbacks(schedule_config: dict[str, Any]) -> list[EvalScheduleCallback]:
    """Optional explicit eval/save steps, e.g. 300 then every 900 (see EvalScheduleCallback)."""
    if not schedule_config:
        return []
    return [
        EvalScheduleCallback(
            first_steps=schedule_config.get("first_steps", []),
            every=int(schedule_config["every"]),
        )
    ]


def train(config: dict[str, Any], fold: int) -> None:
    model_config = config["model"]
    dataset_config = config["datasets"]
    path_config = config["paths"]
    scene_config = config["scene"]
    validation_config = config["validation"]
    training_config = config["training"]
    objective_config = config.get("objective", {})
    distill = objective_config.get("distill", False)

    cache_dir = str(Path(path_config["cache_dir"]))
    output_dir = Path(path_config["output_root"]) / f"fold-{fold}"
    sample_rate = scene_config["sample_rate"]
    model_dtype = resolve_load_dtype(model_config["load_dtype"])

    print("Loading datasets...")
    train_speech_ds, validation_speech_ds = load_speech_splits(
        dataset_config, validation_config, cache_dir
    )
    noise_ds = load_noise(dataset_config, cache_dir)
    train_noise_ds = load_training_noise(dataset_config, cache_dir, noise_ds)
    train_rir_ds, validation_rir_ds = load_rir_folds(dataset_config, fold, cache_dir)

    clean_anchor_ds = load_clean_anchors(dataset_config, cache_dir)

    conv_val_dataset = None
    conv_val_cache = None
    conv_val_examples = int(validation_config.get("conversational_wer_examples", 0))
    conv_val_parquet = dataset_config.get("conversational_validation_parquet")
    if conv_val_parquet and conv_val_examples > 0:
        conv_raw_ds = load_clean_parquet(
            parquet_pattern=conv_val_parquet,
            text_column=dataset_config["text_column"],
            min_seconds=dataset_config.get("conversational_val_min_duration_seconds", 0.2),
            max_chars=dataset_config.get("max_transcript_chars", 1000),
            cache_dir=cache_dir,
        )
        conv_raw_ds = conv_raw_ds.shuffle(seed=validation_config["seed"]).select(
            range(min(conv_val_examples, len(conv_raw_ds)))
        )
        conv_val_dataset = CleanSceneListDataset(conv_raw_ds, sample_rate)
        conv_val_cache = conversational_cache_path(
            cache_dir=cache_dir,
            parquet_path=conv_val_parquet,
            sample_rate=sample_rate,
            seed=validation_config["seed"],
            num_examples=len(conv_val_dataset),
            text_column=dataset_config["text_column"],
            min_duration_seconds=dataset_config.get("conversational_val_min_duration_seconds", 0.2),
            max_transcript_chars=dataset_config.get("max_transcript_chars", 1000),
        )

    print(
        f"Dataset rows: training speech={len(train_speech_ds)}, "
        f"validation speech={len(validation_speech_ds)}, noise={len(noise_ds)} (training {len(train_noise_ds)}), "
        f"training RIRs={len(train_rir_ds)}, validation RIRs={len(validation_rir_ds)}"
        + (f", clean anchors={len(clean_anchor_ds)}" if clean_anchor_ds is not None else "")
        + (f", conv val={len(conv_val_dataset)}" if conv_val_dataset is not None else "")
    )

    processor = AutoProcessor.from_pretrained(model_config["model_id"], cache_dir=cache_dir)
    processor_sample_rate = int(processor.feature_extractor.sampling_rate)
    if processor_sample_rate != sample_rate:
        raise ValueError(
            f"Scene rate {sample_rate} does not match processor rate "
            f"{processor_sample_rate}"
        )

    model = build_student(model_config["model_id"], cache_dir, model_dtype)

    train_dataset = build_train_scene_dataset(
        config, train_speech_ds, train_noise_ds, train_rir_ds, clean_anchor_ds
    )
    validation_dataset = SceneDataset(
        speech_ds=validation_speech_ds,
        noise_ds=noise_ds,
        rir_ds=validation_rir_ds,
        base_seed=validation_config["seed"],
        sample_rate=sample_rate,
        number_of_noises=scene_config["number_of_noises"],
        clean_probability=validation_config["clean_probability"],
    )

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": TrainingArguments(output_dir=str(output_dir), **training_config),
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": build_collator(
            processor=processor,
            sample_rate=sample_rate,
            language=scene_config["language"],
            # Mask under CE, never under KL: the target is base's own distribution.
            mask_punctuation=objective_config.get("mask_punctuation", not distill),
        ),
        "processing_class": processor,
        "callbacks": [
            SceneEpochCallback(dataset=train_dataset),
            *eval_schedule_callbacks(config.get("schedule", {})),
            BandWERCallback(
                dataset=validation_dataset,
                processor=processor,
                language=scene_config["language"],
                sample_rate=sample_rate,
                num_examples=validation_config["wer_examples"],
                batch_size=validation_config["wer_batch_size"],
                max_new_tokens=validation_config["wer_max_new_tokens"],
                scene_cache=validation_cache_path(
                    cache_dir=cache_dir,
                    fold=fold,
                    dataset_config=dataset_config,
                    scene_config=scene_config,
                    validation_config=validation_config,
                ),
                conversational_dataset=conv_val_dataset,
                conversational_num_examples=conv_val_examples,
                conversational_scene_cache=conv_val_cache,
            ),
        ],
    }

    if distill:
        # Inference only, no optimizer state; match configured training precision.
        teacher_dtype = resolve_teacher_dtype(training_config, model_dtype)
        teacher_model = build_teacher(model_config["model_id"], cache_dir, teacher_dtype)
        trainer = DistillTrainer(
            **trainer_kwargs,
            teacher_model=teacher_model,
            temperature=objective_config.get("temperature", 1.0),
            ce_weight=objective_config.get("ce_weight", 0.0),
        )
        # Trainer only moves its own model; the teacher has to follow.
        teacher_model.to(trainer.args.device)
    else:
        trainer = Trainer(**trainer_kwargs)

    # Picks up an interrupted run on a rented box; None on a clean start.
    last_checkpoint = get_last_checkpoint(str(output_dir)) if output_dir.is_dir() else None
    if last_checkpoint is not None:
        print(f"Resuming from {last_checkpoint}")

    trainer.train(resume_from_checkpoint=last_checkpoint)
    trainer.save_model()


def main(argv: Sequence[str] | None = None) -> int:
    run_args = parse_args(argv)
    train(load_config(run_args.config), run_args.fold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())