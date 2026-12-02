"""Replace clean-anchor training text with frozen Musci's own transcripts.

Why (docs/v3-analysis-and-v4-plan.md, review notes): under ce_weight=0 the
transcript is never a target; it only selects the decoder path along which
student and teacher next-token distributions are compared. On clean anchors
(student audio == teacher audio) the behaviour we want to keep is Musci's own
output -- disfluencies dropped, backchannels short, normal casing. Comparing
along that output pins the encoder exactly there. The corpus text (AMI ALL CAPS
verbatim, VoxPopuli raw) stays in `text_reference` for auditing.

Rows where Musci returns an empty transcript are dropped (a KL over a lone EOS
carries almost no signal) and counted in the summary.
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch

DEFAULT_MODEL = "Musci-research/Musci-ASR-qwen-1019-hf"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path(".hf_cache"))
    parser.add_argument("--language", default="English")
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=2048,
        help="Rows read per chunk; sorted by duration inside a chunk to cut padding.",
    )
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)

    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

    from eval_utils.transcribe import transcribe_batch

    processor = AutoProcessor.from_pretrained(
        args.model_id, revision=args.revision, cache_dir=str(args.cache_dir)
    )
    model = (
        Qwen3ASRForConditionalGeneration.from_pretrained(
            args.model_id,
            revision=args.revision,
            cache_dir=str(args.cache_dir),
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        .eval()
        .cuda()
    )

    source = pq.ParquetFile(args.input)
    schema = source.schema_arrow
    if "text_reference" not in schema.names:
        raise ValueError("input lacks text_reference; build it with scripts/build_clean_anchors.py")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    writer = pq.ParquetWriter(temporary, schema)

    total = kept = empty = 0
    changed_by_domain: dict[str, list[int]] = {}
    examples: list[dict[str, str]] = []
    try:
        for chunk in source.iter_batches(batch_size=args.chunk_rows):
            rows = chunk.to_pylist()
            if args.limit:
                rows = rows[: max(0, args.limit - total)]
            if not rows:
                break
            total += len(rows)
            audios = []
            for row in rows:
                audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                if rate != args.sample_rate:
                    raise ValueError(f"{row['id']}: expected {args.sample_rate} Hz, got {rate}")
                audios.append(audio)

            order = np.argsort([a.size for a in audios])
            hypotheses: list[str] = [""] * len(rows)
            for start in range(0, len(order), args.batch_size):
                idx = order[start : start + args.batch_size]
                outputs = transcribe_batch(
                    model=model,
                    processor=processor,
                    scenes=[{"audio": audios[i]} for i in idx],
                    language=args.language,
                    sample_rate=args.sample_rate,
                    max_new_tokens=args.max_new_tokens,
                    device=model.device,
                    model_dtype=torch.bfloat16,
                )
                for i, text in zip(idx, outputs, strict=True):
                    hypotheses[int(i)] = text.strip()

            out_rows = []
            for row, hyp in zip(rows, hypotheses, strict=True):
                if not hyp or "\t" in hyp or "\n" in hyp:
                    empty += 1
                    continue
                stats = changed_by_domain.setdefault(row["domain"], [0, 0])
                stats[0] += 1
                stats[1] += hyp != row["text_reference"]
                if len(examples) < 20 and hyp.lower() != row["text_reference"].lower():
                    examples.append(
                        {"domain": row["domain"], "reference": row["text_reference"], "musci": hyp}
                    )
                row["text_normalized"] = hyp
                out_rows.append(row)
            kept += len(out_rows)
            if out_rows:
                writer.write_table(pa.Table.from_pylist(out_rows, schema=schema))
            print(f"labelled {total} rows (kept {kept}, empty {empty})", flush=True)
            if args.limit and total >= args.limit:
                break
    finally:
        writer.close()

    if kept == 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("no rows kept")
    temporary.replace(args.output)
    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "model_id": args.model_id,
        "revision": args.revision,
        "rows_in": total,
        "rows_kept": kept,
        "rows_empty_dropped": empty,
        "rows_and_text_changed_by_domain": changed_by_domain,
        "examples": examples,
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "examples"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
