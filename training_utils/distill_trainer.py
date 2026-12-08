from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from transformers import Trainer

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module

TEACHER_PREFIX = "teacher_"


def split_teacher_inputs(inputs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    student = {k: v for k, v in inputs.items() if not k.startswith(TEACHER_PREFIX)}
    teacher = {
        k[len(TEACHER_PREFIX):]: v for k, v in inputs.items() if k.startswith(TEACHER_PREFIX)
    }
    return student, teacher


def _resolve_autocast_dtype(args: Any) -> torch.dtype | None:
    if getattr(args, "bf16", False):
        return torch.bfloat16
    if getattr(args, "fp16", False):
        return torch.float16
    return None


class DistillTrainer(Trainer):
    def __init__(
        self,
        *args: Any,
        teacher_model: Module,
        temperature: float = 1.0,
        ce_weight: float = 0.0,
        **kwargs: Any,
    ) -> None:
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if not 0.0 <= ce_weight <= 1.0:
            raise ValueError(f"ce_weight must be in [0, 1], got {ce_weight}")
        super().__init__(*args, **kwargs)
        self._teacher_model = teacher_model
        self._temperature = float(temperature)
        self._ce_weight = float(ce_weight)

    def label_shift(self) -> int:
        """Decoder-only (Qwen3-ASR): logits[t] predicts token t+1, so labels shift by one.
        Encoder-decoder (Cohere): the processor already shifted decoder_input_ids against
        labels, so logits[t] scores labels[t]."""
        config = getattr(self.model, "config", None)
        return 0 if getattr(config, "is_encoder_decoder", False) else 1

    @staticmethod
    def select_supervised(logits: Tensor, labels: Tensor, shift: int) -> tuple[Tensor, Tensor]:
        """Logits at the supervised text positions and the tokens they should predict.

        Each side is selected on its own labels, so dry teacher audio (fewer audio frames for
        Qwen3-ASR) still lines up token for token with the student; scripts/verify_kl.py checks
        this selection against the labels on real weights.
        """
        if shift:
            logits = logits[:, :-shift]
        targets = labels[:, shift:]
        mask = targets != -100
        return logits[mask], targets[mask]

    def compute_loss(
        self,
        model: Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: int | Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor | tuple[Tensor, Any]:
        student_inputs, teacher_inputs = split_teacher_inputs(inputs)
        if not teacher_inputs:
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
                **kwargs,
            )

        # Pop labels before forwarding so neither model runs an unused full-vocab
        # fp32 cross-entropy pass inside Qwen3ASRForConditionalGeneration.forward.
        student_labels = student_inputs.pop("labels")
        teacher_labels = teacher_inputs.pop("labels")

        shift = self.label_shift()
        student_outputs = model(**student_inputs)

        # accelerate autocasts only the model it prepared; mirror training precision
        # on the frozen teacher without hardcoding bfloat16.
        autocast_dtype = _resolve_autocast_dtype(self.args)
        autocast_ctx = (
            torch.autocast(self.args.device.type, dtype=autocast_dtype)
            if autocast_dtype is not None
            else contextlib.nullcontext()
        )
        with torch.no_grad(), autocast_ctx:
            teacher_logits = self._teacher_model(**teacher_inputs).logits

        # Select supervised text positions independently on each side so dry
        # teacher audio (fewer <|audio_pad|> frames) aligns 1-to-1 with student
        # text tokens without ever materializing full-sequence fp32 logits.
        s_logits, student_targets = self.select_supervised(student_outputs.logits, student_labels, shift)
        t_logits, _ = self.select_supervised(teacher_logits, teacher_labels, shift)

        s_count = int(student_targets.numel())
        t_count = int(t_logits.shape[0])
        if s_count != t_count:
            raise ValueError(
                f"Student and teacher supervised token counts differ ({s_count} vs {t_count}); "
                "ensure student and teacher batches share identical transcripts and label masking."
            )

        if s_count == 0:
            zero = student_outputs.logits.sum() * 0.0
            return (zero, student_outputs) if return_outputs else zero

        s_logits = s_logits.float()
        t_logits = t_logits.float()

        teacher_probs = (t_logits / self._temperature).softmax(dim=-1)
        student_logp = (s_logits / self._temperature).log_softmax(dim=-1)
        # Guard 0 * -inf = NaN if any logit were ever masked to -inf.
        terms = torch.where(teacher_probs > 0, teacher_probs * student_logp, 0.0)
        kl_sum = -terms.sum() * (self._temperature**2)

        # Normalize by num_items_in_batch when Trainer supplies the GA-summed
        # token count, avoiding 2x loss/gradient inflation under gradient accumulation.
        if num_items_in_batch is not None:
            if isinstance(num_items_in_batch, torch.Tensor):
                denom = num_items_in_batch.to(device=kl_sum.device, dtype=kl_sum.dtype).clamp_min(1.0)
            else:
                denom = torch.tensor(
                    max(1.0, float(num_items_in_batch)), device=kl_sum.device, dtype=kl_sum.dtype
                )
        else:
            denom = torch.tensor(float(s_count), device=kl_sum.device, dtype=kl_sum.dtype)

        loss = kl_sum / denom

        if self._ce_weight > 0.0:
            ce_loss = F.cross_entropy(s_logits, student_targets, reduction="sum") / denom
            loss = (1.0 - self._ce_weight) * loss + self._ce_weight * ce_loss

        # Mirror HF Trainer.compute_loss: when average_tokens_across_devices is
        # enabled on multi-GPU runs, num_items_in_batch is summed across all
        # ranks, so scale back up to undo DDP's 1/N gradient average.
        if (
            self.args.average_tokens_across_devices
            and (self.model_accepts_loss_kwargs or self.compute_loss_func)
            and num_items_in_batch is not None
        ):
            loss_scale = self.accelerator.num_processes
            if (pc := getattr(self.accelerator, "parallelism_config", None)) is not None:
                loss_scale //= pc.tp_size
            loss = loss * (loss_scale if self.args.n_gpu <= 1 else self.args.n_gpu)

        return (loss, student_outputs) if return_outputs else loss
