"""Submit one budget-limited Tiro evaluation; defaults to a read-only preflight."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True,
                        help="Commit sha to score; resolved and pinned before launch.")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--bucket", default="rohansheth/tiro-open-asr")
    parser.add_argument("--timeout-minutes", type=int, default=75)
    parser.add_argument("--max-usd", type=float, default=7.0,
                        help="Refuse to launch if timeout x H200 price exceeds this.")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Eval batch size; use ~64 when the revision decodes with num_beams=3.")
    parser.add_argument("--only", default="",
                        help="Comma-separated subset of run_openasr_job.DATASETS labels, for smoke tests.")
    parser.add_argument("--allow-concurrent", action="store_true",
                        help="Launch even if another tiro-openasr job is running (each still capped by --max-usd).")
    args = parser.parse_args()
    api = HfApi()
    identity = api.whoami()
    if identity["name"] != "rohansheth":
        raise RuntimeError("Expected rohansheth's account")
    api.bucket_info(args.bucket)
    # Pin a branch name (e.g. "main") to the exact commit, so the receipt says what was scored.
    revision = api.model_info(args.model_id, revision=args.revision).sha
    hardware = next(h for h in api.list_jobs_hardware() if h.name == "h200")
    if hardware.unit_label != "minute":
        raise RuntimeError("Unexpected hardware billing unit")
    if not 5 <= args.timeout_minutes <= 180:
        raise ValueError("Timeout must be between 5 and 180 minutes")
    # Worst case is the hard timeout. For scale, v2 on the legacy 8 splits took ~37 min.
    max_compute_usd = hardware.unit_cost_usd * args.timeout_minutes
    if max_compute_usd > args.max_usd:
        raise RuntimeError(f"Worst-case H200 cost ${max_compute_usd:.2f} exceeds --max-usd {args.max_usd}")
    # Per-run cap only. The old cumulative reserve counted a CANCELED job with no
    # finished_at as still running, which blocked every future launch.
    active = [
        j for j in api.list_jobs(labels={"task": "tiro-openasr"})
        if j.status.stage not in {"COMPLETED", "ERROR", "CANCELED", "DELETED"}
    ]
    if active and not args.allow_concurrent:
        raise RuntimeError(f"An evaluation already exists: {[j.id for j in active]}")
    script = Path(__file__).with_name("run_openasr_job.py")
    payload = base64.b64encode(script.read_bytes()).decode("ascii")
    run_id = datetime.now(timezone.utc).strftime("tiro-%Y%m%dT%H%M%SZ")
    plan = {
        "run_id": run_id,
        "bucket": args.bucket,
        "image": "hf.co/spaces/hf-audio/open-asr-leaderboard-transformers",
        "flavor": "h200",
        "timeout_seconds": args.timeout_minutes * 60,
        "max_compute_usd": round(max_compute_usd, 4),
        "model_id": args.model_id,
        "model_revision": revision,
        "batch_size": args.batch_size,
        "only": args.only or "all 7 public",
        "upstream_revision": "b8062fcb25390105385e1b29c84415b9c80e8986",
        "official_image_space_revision_at_submission": api.space_info(
            "hf-audio/open-asr-leaderboard-transformers"
        ).sha,
    }
    print(json.dumps(plan, indent=2))
    if not args.launch:
        return
    receipt_dir = Path(__file__).resolve().parents[1] / "results" / "openasr" / run_id
    receipt_dir.mkdir(parents=True, exist_ok=False)
    (receipt_dir / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    job = api.run_job(
        image=plan["image"],
        command=["python", "-u", "-c", f"import base64; exec(compile(base64.b64decode('{payload}'), 'run_openasr_job.py', 'exec'))"],
        env={
            "OPENASR_RUN_ID": run_id,
            "OPENASR_MODEL_ID": args.model_id,
            "OPENASR_MODEL_REVISION": revision,
            "OPENASR_BATCH_SIZE": str(args.batch_size),
            **({"OPENASR_ONLY": args.only} if args.only else {}),
            "OPENASR_SOFT_TIMEOUT": str(plan["timeout_seconds"] - 200),
            "OPENASR_HARD_TIMEOUT": str(plan["timeout_seconds"]),
            "PYTHONUNBUFFERED": "1",
        },
        secrets={"HF_TOKEN": get_token()},
        flavor="h200",
        timeout=plan["timeout_seconds"],
        name="tiro-openasr-english",
        labels={"task": "tiro-openasr", "run": run_id},
        volumes=[Volume(type="bucket", source=args.bucket, mount_path="/results", read_only=False)],
        namespace="rohansheth",
    )
    receipt = {**plan, "job_id": job.id, "job_url": job.url, "status": job.status.stage}
    (receipt_dir / "job.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    print("Receipt:", receipt_dir / "job.json")


if __name__ == "__main__":
    main()
