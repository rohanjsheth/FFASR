"""Run the pinned upstream OpenASR English suite inside its official HF Job image."""

from __future__ import annotations

import difflib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request


# 2026-11-26 main: the leaderboard's current 7-split "public" family (with URGENT2024).
# The old 48219c6 pin scored the legacy 8-split table, which is not what the board
# ranks today, so v1/v2 numbers from it are not comparable to Musci's 5.15.
UPSTREAM_REVISION = "b8062fcb25390105385e1b29c84415b9c80e8986"
# Cohere Transcribe 2 (cohere_asr_v2) landed in transformers on 2026-12-07, after the official
# image was last built, so runs of it install the commit c1 was trained with inside the job.
COHERE_V2_TRANSFORMERS = (
    "transformers @ https://github.com/huggingface/transformers/archive/"
    "4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0.tar.gz"
)
# Both required, so a run can never silently score a default checkpoint.
MODEL_ID = os.environ["OPENASR_MODEL_ID"]
MODEL_REVISION = os.environ["OPENASR_MODEL_REVISION"]
DEFAULT_DATASET = "hf-audio/open-asr-leaderboard"
# The seven "public" datasets in transformers/submit_jobs_qwen3asr.sh, i.e. the ones
# normalizer.eval_utils scores into the leaderboard's public mean. Smaller sets first
# so a timeout still leaves useful completed results.
DATASETS = [
    ("voxpopuli", DEFAULT_DATASET, "voxpopuli_cleaned_aa", "test"),
    ("ami", DEFAULT_DATASET, "ami_cleaned", "test"),
    ("monsoon", "VoiceArena/Monsoon_en_IN_test", "", "test"),
    ("earnings22", "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked", "", "test"),
    ("gigaspeech", DEFAULT_DATASET, "gigaspeech_cleaned", "test"),
    ("spgispeech", DEFAULT_DATASET, "spgispeech", "test"),
    ("urgent2024", DEFAULT_DATASET, "urgent2024", "test"),
]

# 256 suits greedy on an H200; beam search multiplies the batch by num_beams, so 3-beam needs ~64.
BATCH_SIZE = int(os.environ.get("OPENASR_BATCH_SIZE", "256"))

_only = os.environ.get("OPENASR_ONLY")
if _only:
    _keep = {name.strip() for name in _only.split(",")}
    DATASETS = [row for row in DATASETS if row[0] in _keep]


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def run_logged(command: list[str], cwd: Path, log_path: Path, seconds: float) -> int:
    """Stream output without buffering whole datasets or printing credentials."""
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            ["timeout", "--signal=TERM", "--kill-after=15", str(max(1, int(seconds))), *command],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = re.sub(r"hf_[A-Za-z0-9]{20,}", "[REDACTED]", line)
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return proc.wait()


# The pinned run_eval.py has no Cohere Transcribe 2 path: its Cohere branch is picked by model
# name and calls the v1 processor, and its generic transcription path reads the prompt length from
# input_ids (v2 returns decoder_input_ids). This adds one branch, keyed on model_type so the base
# and fine-tunes take the same path; loading, normalisation and scoring stay upstream's.
COHERE_V2_PATCH = [
    (
        '    is_gemma4 = "gemma-4" in args.model_id.lower()\n',
        '    is_gemma4 = "gemma-4" in args.model_id.lower()\n'
        '    is_cohere_v2 = config.model_type == "cohere_asr_v2"\n'
        "    if is_cohere_v2:\n"
        "        is_cohere = False\n",
    ),
    (
        "        elif has_transcription_processor:\n"
        '            if "voxtral" in args.model_id.lower():\n',
        "        elif is_cohere_v2:\n"
        "            inputs = processor.apply_transcription_request(\n"
        '                audio=audios, language="en", processor_kwargs={"sampling_rate": sampling_rate}\n'
        "            )\n"
        "            # Audio past Cohere's clip limit is split into chunks, one generated row each.\n"
        '            cohere_v2_rows = [int(sample) for sample, _ in inputs.pop("audio_chunk_index")]\n'
        '            prompt_len = inputs["decoder_input_ids"].shape[1]\n'
        "        elif has_transcription_processor:\n"
        '            if "voxtral" in args.model_id.lower():\n',
    ),
    (
        "        elif has_transcription_processor or texts is not None:\n",
        "        elif is_cohere_v2:\n"
        "            rows = processor.batch_decode(pred_ids[:, prompt_len:], skip_special_tokens=True)\n"
        "            merged = {}\n"
        "            for sample, row in zip(cohere_v2_rows, rows, strict=True):\n"
        "                merged.setdefault(sample, []).append(row.strip())\n"
        "            # Same parenthesis handling upstream applies to Cohere v1 output.\n"
        '            pred_text = [remove_brackets(" ".join(merged[s])) for s in sorted(merged)]\n'
        "        elif has_transcription_processor or texts is not None:\n",
    ),
]


def patch_cohere_v2(runner: Path, output: Path) -> Path:
    source = runner.read_text()
    patched = source
    for old, new in COHERE_V2_PATCH:
        if patched.count(old) != 1:
            raise RuntimeError(f"Cohere v2 patch anchor not found exactly once: {old!r}")
        patched = patched.replace(old, new)
    target = runner.with_name("run_eval_cohere_v2.py")
    target.write_text(patched)
    diff = difflib.unified_diff(
        source.splitlines(keepends=True), patched.splitlines(keepends=True),
        "transformers/run_eval.py", "transformers/run_eval_cohere_v2.py",
    )
    (output / "run_eval_cohere_v2.diff").write_text("".join(diff))
    return target


def main() -> int:
    started = time.monotonic()
    deadline = started + int(os.environ.get("OPENASR_SOFT_TIMEOUT", "6100"))
    output = Path("/results") / os.environ["OPENASR_RUN_ID"]
    output.mkdir(parents=True, exist_ok=False)
    work = Path(tempfile.mkdtemp(prefix="tiro-openasr-"))
    archive = work / "upstream.tar.gz"
    urllib.request.urlretrieve(
        f"https://codeload.github.com/huggingface/open_asr_leaderboard/tar.gz/{UPSTREAM_REVISION}",
        archive,
    )
    with tarfile.open(archive) as source:
        source.extractall(work, filter="data")
    upstream = work / f"open_asr_leaderboard-{UPSTREAM_REVISION}"
    shutil.copy2(archive, output / "upstream.tar.gz")
    runner = upstream / "transformers" / "run_eval.py"
    os.environ["PYTHONPATH"] = str(upstream)
    os.environ["PYTHONUNBUFFERED"] = "1"
    # Upstream scoring exhausts pthread_create on high-core boxes otherwise.
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

    from huggingface_hub import hf_hub_download

    model_type = json.loads(
        Path(hf_hub_download(MODEL_ID, "config.json", revision=MODEL_REVISION)).read_text()
    )["model_type"]
    upstream_runner = "transformers/run_eval.py (unmodified)"
    transformers_install = "image default"
    if model_type == "cohere_asr_v2":
        rc = run_logged(
            [sys.executable, "-m", "pip", "install", "--no-cache-dir", COHERE_V2_TRANSFORMERS],
            work, output / "pip_install.log", 900,
        )
        if rc:
            raise RuntimeError(f"Installing {COHERE_V2_TRANSFORMERS} failed ({rc})")
        transformers_install = COHERE_V2_TRANSFORMERS
        runner = patch_cohere_v2(runner, output)
        upstream_runner = "transformers/run_eval.py + cohere_asr_v2 branch (run_eval_cohere_v2.diff)"

    versions = {}
    for package in ("torch", "transformers", "datasets", "huggingface_hub", "tokenizers", "kaldialign"):
        versions[package] = importlib.metadata.version(package)
    import torch
    from transformers import (
        AutoConfig, AutoProcessor, MODEL_FOR_MULTIMODAL_LM_MAPPING, MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING,
    )

    config = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    mapping = MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING if model_type == "cohere_asr_v2" else MODEL_FOR_MULTIMODAL_LM_MAPPING
    if type(config) not in mapping:
        raise RuntimeError(f"Transformers {versions['transformers']} cannot load {model_type} natively")
    if not hasattr(processor, "apply_transcription_request"):
        raise RuntimeError(f"Processor for {model_type} lacks apply_transcription_request")

    provenance = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "upstream_revision": UPSTREAM_REVISION,
        "model_type": model_type,
        "upstream_runner": upstream_runner,
        "transformers_install": transformers_install,
        "image": "hf.co/spaces/hf-audio/open-asr-leaderboard-transformers",
        "versions": versions,
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": BATCH_SIZE,
        "warmup_steps": 1,
        "max_new_tokens": 512,
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "datasets": DATASETS,
        "hardware_timeout_seconds": int(os.environ.get("OPENASR_HARD_TIMEOUT", "6300")),
        "soft_timeout_seconds": int(os.environ.get("OPENASR_SOFT_TIMEOUT", "6100")),
        "scoring": "upstream normalizer.eval_utils.score_results (including chunk merge and compound handling)",
    }
    write_json(output / "provenance.json", provenance)
    print("PROVENANCE", json.dumps(provenance), flush=True)
    status: dict = {"stage": "running", "completed": [], "failed": [], "current": None}
    manifests = output / "manifests"
    manifests.mkdir()

    def save_status() -> None:
        status["elapsed_seconds"] = round(time.monotonic() - started, 1)
        write_json(output / "status.json", status)

    for label, dataset_path, dataset_config, split in DATASETS:
        if deadline - time.monotonic() < 120:
            status["stage"] = "budget_timeout"
            break
        status["current"] = label
        save_status()
        dataset_work = work / label
        dataset_work.mkdir()
        command = [
            sys.executable, "-u", str(runner),
            "--model_id", MODEL_ID, "--revision", MODEL_REVISION,
            "--dataset_path", dataset_path, "--dataset", dataset_config,
            "--split", split, "--device", "0", "--batch_size", str(BATCH_SIZE),
            "--max_eval_samples", "-1", "--max_new_tokens", "512",
            "--warmup_steps", "1",
        ]
        print("START_DATASET", label, flush=True)
        rc = run_logged(command, dataset_work, output / f"{label}.log", deadline - time.monotonic())
        files = list((dataset_work / "results").glob("*.jsonl"))
        for result in files:
            shutil.copy2(result, manifests / result.name)
        if rc or not files:
            status["failed"].append({"dataset": label, "returncode": rc, "manifests": len(files)})
            save_status()
            if rc in (124, 137):
                status["stage"] = "budget_timeout"
                break
            # A loader/config failure is likely shared across datasets. Stop early.
            if not status["completed"]:
                status["stage"] = "failed"
                break
            continue
        status["completed"].append(label)
        save_status()
        print("COMPLETE_DATASET", label, flush=True)

    if list(manifests.glob("*.jsonl")) and deadline - time.monotonic() > 10:
        # Keep the leaderboard's own composite and the raw per-dataset results;
        # the summary table it prints goes to scores.log.
        scoring = (
            "import json, sys; from normalizer.eval_utils import score_results; "
            "composite, results = score_results(sys.argv[1], sys.argv[2], families=['public'], num_workers=1); "
            "open(sys.argv[3], 'w').write(json.dumps({'composite_wer': composite, 'results': results}, indent=2, default=str))"
        )
        status["scoring_returncode"] = run_logged(
            [sys.executable, "-u", "-c", scoring, str(manifests), MODEL_ID, str(output / "scores.json")],
            upstream, output / "scores.log", max(10, deadline - time.monotonic()),
        )
    if status["stage"] == "running":
        status["stage"] = "completed" if len(status["completed"]) == len(DATASETS) else "partial"
    status["current"] = None
    save_status()
    print("FINAL_STATUS", json.dumps(status), flush=True)
    return 0 if status["stage"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
