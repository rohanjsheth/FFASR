"""Pre-training correctness check: clean-clean KL through the real DistillTrainer loss.

Student and teacher are the same weights; on identical clean audio (feature dither off) the
true KL(teacher || student) per supervised token must be ~0. A label shift error, a mask
mismatch or crossed student/teacher inputs makes it large. A negative control (teacher hears
a different clip under the same transcript) must come out far larger, so the check can fail.

DistillTrainer's loss is cross-entropy to the teacher's soft targets; KL = loss - H(teacher),
with H(teacher) from a separate teacher pass on the same inputs.

A label shift applied the same way to both sides leaves that KL at 0, so a second check runs
the loss's own position selection (DistillTrainer.select_supervised) on the teacher: on anchors
labelled with the model's own greedy transcripts, its top-1 token must match the label at
nearly every supervised position. Off by one position, agreement collapses.

Prints VERIFY_OK, or exits 1 with VERIFY_FAIL.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import AutoProcessor, TrainingArguments

from training_utils.distill_trainer import DistillTrainer, split_teacher_inputs


def teacher_stats(trainer: DistillTrainer, teacher: Any, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher entropy and top-1 agreement with the labels, at the loss's own positions."""
    _, teacher_inputs = split_teacher_inputs(batch)
    labels = teacher_inputs.pop("labels")
    logits, targets = trainer.select_supervised(teacher(**teacher_inputs).logits, labels, trainer.label_shift())
    logp = logits.float().log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1).mean()
    agreement = (logp.argmax(-1) == targets).float().mean()
    return entropy, agreement


def clean_kl(
    trainer: DistillTrainer, teacher: Any, batch: dict[str, Any], autocast_dtype: torch.dtype | None
) -> tuple[float, float, float, float]:
    """(KL, loss, teacher entropy, teacher top-1 label agreement) per supervised token."""
    model = trainer.model
    device = trainer.args.device
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
    ctx = (
        torch.autocast(device.type, dtype=autocast_dtype)
        if autocast_dtype is not None
        else torch.autocast(device.type, enabled=False)
    )
    with torch.no_grad(), ctx:
        loss = trainer.compute_loss(model, dict(batch)).float()
        entropy, agreement = teacher_stats(trainer, teacher, dict(batch))
    return float(loss - entropy), float(loss), float(entropy), float(agreement)


def load_clips(parquet: Path, count: int, text_column: str, max_seconds: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=256, columns=["audio", text_column]):
        for row in batch.to_pylist():
            audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if rate != 16000 or not row.get(text_column) or audio.size > max_seconds * rate:
                continue
            rows.append({"audio": audio, "text": row[text_column]})
            if len(rows) == count:
                return rows
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--anchor-clips", type=Path, required=True,
                        help="Clean clips labelled with this model's own transcripts.")
    parser.add_argument("--per-file", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--text-column", default="text_normalized")
    parser.add_argument("--language", default="English")
    parser.add_argument("--cache-dir", default=".hf_cache")
    parser.add_argument("--max-clean-kl", type=float, default=0.02, help="nats per token")
    parser.add_argument("--min-control-ratio", type=float, default=20.0)
    parser.add_argument("--min-label-agreement", type=float, default=0.9)
    args = parser.parse_args()

    from training_utils.model_family import build_collator, build_student, build_teacher

    processor = AutoProcessor.from_pretrained(args.model_id, cache_dir=args.cache_dir)
    if hasattr(processor.feature_extractor, "dither"):
        processor.feature_extractor.dither = 0.0  # identical features on both sides
    collator = build_collator(processor, 16000, args.language, mask_punctuation=False)
    student = build_student(args.model_id, args.cache_dir, torch.float32).cuda().eval()
    teacher = build_teacher(args.model_id, args.cache_dir, torch.bfloat16).cuda()
    trainer = DistillTrainer(
        model=student,
        args=TrainingArguments(output_dir="/tmp/verify_kl", bf16=True, report_to="none"),
        teacher_model=teacher,
        data_collator=collator,
    )

    clips = load_clips(args.anchor_clips, args.per_file, args.text_column, 29.0)
    if len(clips) < 2 * args.batch_size:
        print(f"VERIFY_FAIL only {len(clips)} usable clips", flush=True)
        return 1
    rng = np.random.default_rng(0)
    clean, control = [], []
    for start in range(0, len(clips) - args.batch_size + 1, args.batch_size):
        group = clips[start : start + args.batch_size]
        same = [{**c, "teacher_audio": c["audio"]} for c in group]
        clean.append(clean_kl(trainer, teacher, collator(same), torch.bfloat16))
        # Negative control: each teacher hears another clip, same transcript.
        perm = np.roll(np.arange(len(group)), 1 + int(rng.integers(len(group) - 1)))
        crossed = [{**c, "teacher_audio": group[j]["audio"]} for c, j in zip(group, perm)]
        control.append(clean_kl(trainer, teacher, collator(crossed), torch.bfloat16))

    kl_clean = float(np.mean([r[0] for r in clean]))
    kl_control = float(np.mean([r[0] for r in control]))
    entropy = float(np.mean([r[2] for r in clean]))
    agreement = float(np.mean([r[3] for r in clean]))
    print(f"clean-clean KL {kl_clean:.5f} nats/token (teacher entropy {entropy:.4f}) over {len(clean)} batches", flush=True)
    print(f"control KL     {kl_control:.4f} nats/token (teacher hears another clip)", flush=True)
    print(f"teacher top-1 = label at supervised positions: {agreement:.3f}", flush=True)
    ok = (
        kl_clean <= args.max_clean_kl
        and kl_control >= args.min_control_ratio * max(kl_clean, 1e-4)
        and agreement >= args.min_label_agreement
    )
    print("VERIFY_OK" if ok else "VERIFY_FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
