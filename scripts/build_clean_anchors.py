"""Build clean conversational KL-anchor and dev parquets from Apache-2.0-compatible corpora.

Why a separate clean conversational anchor pool (docs/v3-analysis-and-v4-plan.md):
- Training v3 strictly on fluent read speech (LibriTTS-R, VCTK, Common Voice)
  at low SNR erased Musci-ASR's encoder-level disfluency suppression ("you know",
  stutters) and headset-bleed rejection on AMI short backchannels.
- Sampling ~15-20% clean-to-clean KL anchor examples (student == teacher == clean
  under frozen Musci) from spontaneous conversational corpora preserves those
  behaviors without fighting far-field denoising/dereverberation.

Training text: the corpus transcripts are stored as `text_reference` only.
`scripts/pseudo_label_anchors.py` then replaces `text_normalized` with frozen
Musci's own transcript of the same clean audio. Under ce_weight=0 the text is
never a target -- it only fixes the decoder path the KL is compared along -- so
using Musci's output keeps the comparison on exactly the behaviour we want to
preserve (no "you know", no stutters), instead of AMI's ALL-CAPS verbatim text.

Licensing guardrail:
- Training anchors (`--source`) ONLY allow commercially permissive sources:
  * `ami_ihm`: edinburghcstr/ami (ihm, CC BY 4.0)
  * `voxpopuli`: facebook/voxpopuli (en, CC0)
  People's Speech was dropped: its `clean` config carries no license column,
  so the per-row CC-BY/CC0 filter kept zero rows.
- `spgispeech_val` (Kensho Non-Commercial) is permitted ONLY in `--val-source`
  for eval-only 300-step drift monitoring and is rejected if passed to `--source`.
"""

from __future__ import annotations

import argparse
import io
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from datasets import Audio, Dataset, Features, Value, load_dataset
from scipy.signal import resample_poly

FEATURES = Features(
    {
        "audio": {"bytes": Value("binary"), "path": Value("string")},
        "id": Value("string"),
        "text_normalized": Value("string"),
        "text_reference": Value("string"),
        "domain": Value("string"),
        "duration": Value("float32"),
    }
)

TRAIN_SOURCES: dict[str, dict[str, Any]] = {
    "ami_ihm": {
        "repo": "edinburghcstr/ami",
        "config": "ihm",
        "split": "train",
        "text_cols": ("text",),
        "id_col": "audio_id",
        "require_license_filter": False,
    },
    "voxpopuli": {
        "repo": "facebook/voxpopuli",
        "config": "en",
        "split": "train",
        "text_cols": ("raw_text", "normalized_text"),
        "id_col": "audio_id",
        "require_license_filter": False,
    },
}

VAL_SOURCES: dict[str, dict[str, Any]] = {
    "ami_ihm_val": {
        "repo": "edinburghcstr/ami",
        "config": "ihm",
        "split": "validation",
        "text_cols": ("text",),
        "id_col": "audio_id",
        "require_license_filter": False,
    },
    "voxpopuli_val": {
        "repo": "facebook/voxpopuli",
        "config": "en",
        "split": "validation",
        "text_cols": ("raw_text", "normalized_text"),
        "id_col": "audio_id",
        "require_license_filter": False,
    },
    # Eval-only (Kensho Non-Commercial): never allowed in training --source.
    "spgispeech_val": {
        "repo": "kensho/spgispeech",
        "config": "S",
        "split": "validation",
        "text_cols": ("transcript", "text"),
        "id_col": "wav_filename",
        "require_license_filter": False,
    },
}

_CC0_RE = re.compile(r"\b(cc0|public\s*domain|pd)\b", re.IGNORECASE)
_CC_BY_RE = re.compile(r"\bcc[\s_-]*by\b", re.IGNORECASE)
_RESTRICTED_RE = re.compile(r"\b(sa|nc|nd|share[\s_-]*alike|non[\s_-]*commercial)\b", re.IGNORECASE)


def is_permissive_license(license_value: str | None) -> bool:
    """Return True only for CC0 / Public Domain or plain CC-BY (no SA/NC/ND)."""
    if not license_value:
        return False
    text = str(license_value).strip()
    if not text:
        return False
    # Normalize slashes/hyphens to spaces so URLs like ".../licenses/by-sa/4.0/" match cleanly.
    normalized = re.sub(r"[/\-_]+", " ", text.lower())
    if _RESTRICTED_RE.search(normalized):
        return False
    if _CC0_RE.search(normalized):
        return True
    if _CC_BY_RE.search(normalized) or "licenses by " in normalized:
        return True
    return False


def parse_source_specs(
    entries: Sequence[str],
    allowed: dict[str, dict[str, Any]],
) -> list[tuple[str, int | None]]:
    parsed: list[tuple[str, int | None]] = []
    for entry in entries:
        name, _, cap = entry.partition(":")
        if name not in allowed:
            raise ValueError(f"Unknown or disallowed source {name!r}; allowed: {sorted(allowed)}")
        parsed_cap = int(cap) if cap else None
        if parsed_cap is not None and parsed_cap <= 0:
            raise ValueError(f"Cap for source {name!r} must be positive, got {parsed_cap}")
        parsed.append((name, parsed_cap))
    return parsed


def _extract_audio_samples(
    audio_field: dict[str, Any],
    sample_rate: int,
) -> tuple[np.ndarray, float]:
    if audio_field.get("bytes") is not None:
        samples, rate = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float64")
    elif audio_field.get("path"):
        samples, rate = sf.read(audio_field["path"], dtype="float64")
    else:
        raise ValueError("Audio field has neither bytes nor path")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    duration = float(samples.size / rate)
    if rate != sample_rate:
        samples = resample_poly(samples, sample_rate, rate)
    return samples, duration


def _pick_text(record: dict[str, Any], text_cols: Sequence[str]) -> str:
    for col in text_cols:
        val = record.get(col)
        if val is not None:
            text = str(val).strip()
            if text:
                return text
    return ""


def iter_source_rows(
    specs: Sequence[tuple[str, int | None]],
    catalog: dict[str, dict[str, Any]],
    *,
    sample_rate: int,
    min_duration_seconds: float,
    max_duration_seconds: float,
    max_transcript_chars: int,
    cache_dir: Path,
    seed: int = 0,
    shuffle_buffer: int = 0,
) -> Iterator[dict[str, Any]]:
    for name, cap in specs:
        cfg = catalog[name]
        stream = load_dataset(
            cfg["repo"],
            cfg["config"],
            split=cfg["split"],
            streaming=True,
            cache_dir=str(cache_dir),
        ).cast_column("audio", Audio(decode=False))
        if shuffle_buffer > 0:
            # Shuffles shard order plus a row buffer. Without it a cap takes the
            # first N rows, i.e. a handful of meetings / sessions.
            stream = stream.shuffle(seed=seed, buffer_size=shuffle_buffer)

        kept = seen = skipped_license = skipped_empty = skipped_duration = 0
        for record in stream:
            seen += 1
            if cfg.get("require_license_filter"):
                lic = record.get("license") or record.get("license_id") or record.get("license_url")
                if not is_permissive_license(lic):
                    skipped_license += 1
                    continue

            text = _pick_text(record, cfg["text_cols"])
            if not text or len(text) > max_transcript_chars or "\t" in text or "\n" in text:
                skipped_empty += 1
                continue

            samples, duration = _extract_audio_samples(record["audio"], sample_rate)
            if not min_duration_seconds <= duration <= max_duration_seconds:
                skipped_duration += 1
                continue

            buf = io.BytesIO()
            sf.write(buf, samples.astype(np.float32), sample_rate, format="WAV", subtype="FLOAT")
            rec_id = str(record.get(cfg["id_col"], seen))
            identifier = f"{name}/{Path(rec_id).stem}"
            kept += 1
            yield {
                "audio": {"bytes": buf.getvalue(), "path": f"{identifier}.wav"},
                "id": identifier,
                "text_normalized": text,
                "text_reference": text,
                "domain": name,
                "duration": float(samples.size / sample_rate),
            }
            if cap is not None and kept >= cap:
                break

        print(
            f"{name}: kept {kept}/{seen} "
            f"(skipped license={skipped_license}, empty={skipped_empty}, duration={skipped_duration})",
            flush=True,
        )
        if kept == 0:
            raise RuntimeError(f"source {name!r} produced zero rows; refusing to write a silent gap")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="NAME[:CAP]",
        help="Training anchor source(s): ami_ihm, voxpopuli.",
    )
    parser.add_argument(
        "--val-source",
        action="append",
        default=[],
        metavar="NAME[:CAP]",
        help="Eval-only conversational dev source(s): ami_ihm_val, voxpopuli_val, spgispeech_val.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--validation-output", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path(".hf_cache"))
    parser.add_argument("--sample-rate", type=int, default=16_000)
    # Keep short backchannels ("Yeah.", "Okay.") for AMI bleed anchoring!
    parser.add_argument("--min-duration-seconds", type=float, default=0.5)
    parser.add_argument("--max-duration-seconds", type=float, default=30.0)
    parser.add_argument("--max-transcript-chars", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--shuffle-buffer",
        type=int,
        default=2000,
        help="Streaming shuffle buffer (rows); 0 takes rows in file order.",
    )
    return parser.parse_args(argv)


def _write_parquet(
    specs: Sequence[tuple[str, int | None]],
    catalog: dict[str, dict[str, Any]],
    output: Path,
    args: argparse.Namespace,
) -> int:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset = Dataset.from_generator(
        iter_source_rows,
        features=FEATURES,
        gen_kwargs={
            "specs": list(specs),
            "catalog": catalog,
            "sample_rate": args.sample_rate,
            "min_duration_seconds": args.min_duration_seconds,
            "max_duration_seconds": args.max_duration_seconds,
            "max_transcript_chars": args.max_transcript_chars,
            "cache_dir": args.cache_dir,
            "seed": args.seed,
            "shuffle_buffer": args.shuffle_buffer,
        },
    ).shuffle(seed=args.seed)
    dataset.to_parquet(output)
    hours = float(np.asarray(dataset["duration"], dtype=np.float64).sum()) / 3600.0
    print(f"wrote {output}  rows={len(dataset)}  {hours:.2f} h", flush=True)
    return len(dataset)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.source and not args.val_source:
        raise ValueError("Specify at least one --source or --val-source")
    if args.source:
        if args.output is None:
            raise ValueError("--output is required when --source is provided")
        train_specs = parse_source_specs(args.source, TRAIN_SOURCES)
        _write_parquet(train_specs, TRAIN_SOURCES, args.output, args)
    if args.val_source:
        if args.validation_output is None:
            raise ValueError("--validation-output is required when --val-source is provided")
        val_specs = parse_source_specs(args.val_source, VAL_SOURCES)
        _write_parquet(val_specs, VAL_SOURCES, args.validation_output, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
