"""Linearly interpolate a fine-tuned checkpoint with its base model in-basin.

Computes W(alpha) = (1 - alpha) * W_base + alpha * W_tuned on the trainable
prefixes (audio_tower + multi_modal_projector by default) and writes one local
bfloat16 Hugging Face checkpoint per alpha.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

DEFAULT_PREFIXES = ("model.audio_tower.", "model.multi_modal_projector.")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-model",
        default="Musci-research/Musci-ASR-qwen-1019-hf",
        help="Starting checkpoint (alpha = 0).",
    )
    parser.add_argument("--base-revision", default=None)
    parser.add_argument(
        "--tuned-model",
        required=True,
        help="Fine-tuned checkpoint trained from --base-model (alpha = 1).",
    )
    parser.add_argument("--tuned-revision", default=None)
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.5, 0.7, 0.85],
        help="Interpolation weights in [0, 1]; 0 = base, 1 = tuned.",
    )
    parser.add_argument(
        "--prefixes",
        nargs="+",
        default=list(DEFAULT_PREFIXES),
        help="Parameter name prefixes to interpolate; all other tensors stay at base.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".hf_cache"))
    return parser.parse_args(argv)


def interpolate_state_dicts(
    base_state: Mapping[str, torch.Tensor],
    tuned_state: Mapping[str, torch.Tensor],
    alpha: float,
    prefixes: Sequence[str] = DEFAULT_PREFIXES,
    output_dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Blend base and tuned tensors on matching prefixes in float32."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if set(base_state) != set(tuned_state):
        missing = sorted(set(base_state) ^ set(tuned_state))
        raise ValueError(f"State dicts have mismatched keys (sample: {missing[:5]})")

    blended: dict[str, torch.Tensor] = {}
    sq_delta_by_prefix = {prefix: 0.0 for prefix in prefixes}
    max_non_prefix_diff = 0.0

    for name, base_tensor in base_state.items():
        tuned_tensor = tuned_state[name]
        matched_prefix = next((p for p in prefixes if name.startswith(p)), None)
        if matched_prefix is not None and torch.is_floating_point(base_tensor):
            b_f32 = base_tensor.detach().float()
            t_f32 = tuned_tensor.detach().float()
            delta = t_f32 - b_f32
            sq_delta_by_prefix[matched_prefix] += float((delta * delta).sum().item())
            blended[name] = (b_f32 + alpha * delta).to(output_dtype)
        else:
            if torch.is_floating_point(base_tensor):
                diff = float((tuned_tensor.detach().float() - base_tensor.detach().float()).abs().max().item())
                max_non_prefix_diff = max(max_non_prefix_diff, diff)
            blended[name] = (
                base_tensor.detach().to(output_dtype)
                if torch.is_floating_point(base_tensor)
                else base_tensor.detach().clone()
            )

    stats = {f"delta_l2:{prefix}": sq**0.5 for prefix, sq in sq_delta_by_prefix.items()}
    stats["max_non_prefix_diff"] = max_non_prefix_diff
    return blended, stats


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    for alpha in args.alphas:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

    cache_dir = str(args.cache_dir)
    print(f"Loading base {args.base_model!r} (rev={args.base_revision})...", flush=True)
    processor = AutoProcessor.from_pretrained(
        args.base_model, revision=args.base_revision, cache_dir=cache_dir
    )
    base_model = Qwen3ASRForConditionalGeneration.from_pretrained(
        args.base_model,
        revision=args.base_revision,
        cache_dir=cache_dir,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    print(f"Loading tuned {args.tuned_model!r} (rev={args.tuned_revision})...", flush=True)
    tuned_model = Qwen3ASRForConditionalGeneration.from_pretrained(
        args.tuned_model,
        revision=args.tuned_revision,
        cache_dir=cache_dir,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    tuned_state = {k: v.detach().clone() for k, v in tuned_model.state_dict().items()}
    del tuned_model

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for alpha in args.alphas:
        blended, stats = interpolate_state_dicts(
            base_state, tuned_state, alpha=alpha, prefixes=args.prefixes
        )
        tag = f"alpha-{alpha:.2f}".replace(".", "p")
        out_path = args.output_dir / tag
        base_model.load_state_dict(blended, strict=True)
        base_model.save_pretrained(out_path)
        processor.save_pretrained(out_path)
        print(f"wrote {out_path}  stats={stats}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
