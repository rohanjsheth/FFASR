"""Pick the per-device batch size for train.py on this GPU before a run.

For each candidate per-device batch size b (gradient accumulation keeps the effective batch at
--effective-batch where it divides evenly):
  1. memory: a few optimizer steps on scenes built only from the longest speech clips, the
     worst case for activation memory; peak reserved memory must leave --headroom free;
  2. speed: --steps optimizer steps on the normal training stream, timed after warm-up.
The learning rate is 0, so the weights never move and the same models serve every candidate.
The DataLoader is also timed alone (CPU scene rendering), so a CPU bottleneck shows up.

Prints `SWEEP_CHOICE per_device=<b> grad_accum=<ga>` and writes the details as JSON.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor, TrainerCallback, TrainingArguments

from train import (
    build_train_scene_dataset,
    load_clean_anchors,
    load_config,
    load_noise,
    load_rir_folds,
    load_speech_splits,
    load_training_noise,
    resolve_load_dtype,
    resolve_teacher_dtype,
)
from training_utils.distill_trainer import DistillTrainer
from training_utils.model_family import build_collator, build_student, build_teacher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--batch-sizes", default="8,16,32")
    parser.add_argument("--effective-batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=10, help="Timed optimizer steps per size.")
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--memory-steps", type=int, default=2)
    parser.add_argument("--longest-clips", type=int, default=512)
    parser.add_argument("--headroom", type=float, default=0.08, help="Fraction of GPU memory kept free.")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


class StepTimer(TrainerCallback):
    def __init__(self) -> None:
        self.times: list[float] = []

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        torch.cuda.synchronize()
        self.times.append(time.perf_counter())


def run_steps(
    model: Any, teacher: Any, dataset: Any, collator: Any, training_config: dict[str, Any],
    per_device: int, grad_accum: int, steps: int, output_dir: Path,
) -> StepTimer:
    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=per_device,
        gradient_accumulation_steps=grad_accum,
        max_steps=steps,
        learning_rate=0.0,
        lr_scheduler_type="constant",
        weight_decay=0.0,
        bf16=training_config.get("bf16", False),
        gradient_checkpointing=training_config.get("gradient_checkpointing", False),
        dataloader_num_workers=training_config.get("dataloader_num_workers", 0),
        save_strategy="no",
        eval_strategy="no",
        logging_steps=1,
        remove_unused_columns=False,
        report_to="none",
        disable_tqdm=True,
    )
    timer = StepTimer()
    trainer = DistillTrainer(
        model=model, args=args, train_dataset=dataset, data_collator=collator,
        teacher_model=teacher, callbacks=[timer],
    )
    teacher.to(trainer.args.device)
    try:
        trainer.train()
    finally:
        del trainer
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    return timer


def main() -> int:
    run = parse_args()
    config = load_config(run.config)
    dataset_config, training_config = config["datasets"], config["training"]
    cache_dir = config["paths"]["cache_dir"]
    sample_rate = config["scene"]["sample_rate"]

    print("Loading datasets...", flush=True)
    train_speech, _ = load_speech_splits(dataset_config, config["validation"], cache_dir)
    musan = load_noise(dataset_config, cache_dir)
    noise = load_training_noise(dataset_config, cache_dir, musan)
    train_rirs, _ = load_rir_folds(dataset_config, run.fold, cache_dir)
    anchors = load_clean_anchors(dataset_config, cache_dir)
    typical = build_train_scene_dataset(config, train_speech, noise, train_rirs, anchors)

    # Worst case: only the longest clips, never the short clean anchors.
    longest = train_speech.sort("duration", reverse=True).select(range(run.longest_clips))
    worst_config = copy.deepcopy(config)
    worst_config["scene"]["clean_anchor_probability"] = 0.0
    worst = build_train_scene_dataset(worst_config, longest, noise, train_rirs, None)
    print(f"longest clips: {longest[0]['duration']:.1f}s .. {longest[-1]['duration']:.1f}s", flush=True)

    model_id = config["model"]["model_id"]
    processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
    objective = config.get("objective", {})
    collator = build_collator(
        processor, sample_rate, config["scene"]["language"],
        mask_punctuation=objective.get("mask_punctuation", not objective.get("distill", False)),
    )
    model_dtype = resolve_load_dtype(config["model"]["load_dtype"])
    model = build_student(model_id, cache_dir, model_dtype)
    teacher = build_teacher(model_id, cache_dir, resolve_teacher_dtype(training_config, model_dtype))

    # CPU side alone: can the workers render scenes as fast as the GPU consumes them?
    loader = DataLoader(
        typical, batch_size=16, collate_fn=collator,
        num_workers=training_config.get("dataloader_num_workers", 0),
    )
    iterator = iter(loader)
    for _ in range(3):
        next(iterator)
    start, batches = time.perf_counter(), 20
    for _ in range(batches):
        next(iterator)
    loader_rate = 16 * batches / (time.perf_counter() - start)
    del iterator, loader
    print(f"DATALOADER {loader_rate:.1f} samples/s", flush=True)

    total_memory = torch.cuda.get_device_properties(0).total_memory
    results: list[dict[str, Any]] = []
    for per_device in [int(b) for b in run.batch_sizes.split(",")]:
        grad_accum = max(1, run.effective_batch // per_device)
        row: dict[str, Any] = {
            "per_device": per_device, "grad_accum": grad_accum,
            "effective_batch": per_device * grad_accum,
        }
        try:
            torch.cuda.reset_peak_memory_stats()
            run_steps(model, teacher, worst, collator, training_config, per_device, grad_accum,
                      run.memory_steps, run.output.parent / "sweep_tmp")
            # The caching allocator keeps freed blocks, so reserved memory climbs towards the
            # card's size whatever the batch; allocated memory is what the step needs. A size
            # fits if the worst case ran without OOM and its allocated peak leaves the headroom.
            row["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            peak = torch.cuda.max_memory_allocated()
            row["peak_allocated_gb"] = round(peak / 2**30, 2)
            row["fits"] = peak <= (1.0 - run.headroom) * total_memory
            timer = run_steps(model, teacher, typical, collator, training_config, per_device,
                              grad_accum, run.warmup_steps + run.steps, run.output.parent / "sweep_tmp")
            timed = timer.times[run.warmup_steps:]
            seconds_per_step = (timed[-1] - timed[0]) / max(len(timed) - 1, 1)
            row["seconds_per_step"] = round(seconds_per_step, 3)
            row["samples_per_second"] = round(row["effective_batch"] / seconds_per_step, 2)
        except torch.OutOfMemoryError:
            row.update(fits=False, error="OOM")
            gc.collect()
            torch.cuda.empty_cache()
        print("SWEEP", json.dumps(row), flush=True)
        results.append(row)

    fitting = [r for r in results if r.get("fits") and "samples_per_second" in r]
    if not fitting:
        print("SWEEP_FAILED no batch size fits", flush=True)
        return 1
    choice = max(fitting, key=lambda r: r["samples_per_second"])
    run.output.write_text(json.dumps({
        "results": results, "choice": choice, "dataloader_samples_per_second": loader_rate,
        "gpu_total_gb": round(total_memory / 2**30, 2),
    }, indent=2))
    print(f"SWEEP_CHOICE per_device={choice['per_device']} grad_accum={choice['grad_accum']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
