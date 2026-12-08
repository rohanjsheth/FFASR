"""Cohere Transcribe 2 training path on a tiny random model with the real processor.

Needs a transformers with CohereAsrV2 (main branch at the time of writing) and the processor
files (tokenizer, feature extractor; no weights). Set COHERE_PROCESSOR_DIR to a local copy to
run offline; otherwise they are fetched from the Hub (~3.5 MB).
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "CohereAsrV2ForConditionalGeneration"):
    pytest.skip("transformers has no CohereAsrV2", allow_module_level=True)

from transformers import (  # noqa: E402
    AutoProcessor,
    CohereAsrV2Config,
    CohereAsrV2ForConditionalGeneration,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from data_utils.data_collator import COHERE_MAX_TRAIN_SECONDS, CohereASRDataCollator  # noqa: E402
from eval_utils.transcribe import transcribe_batch, transcribe_with_scores  # noqa: E402
from training_utils.distill_trainer import DistillTrainer  # noqa: E402
from training_utils.eval_schedule import EvalScheduleCallback  # noqa: E402
from training_utils.model_family import (  # noqa: E402
    COHERE_ASR_V2,
    build_collator,
    cohere_language_code,
    processor_family,
    trainable_audio_modules,
)

SR = 16_000
PROCESSOR_SOURCE = os.environ.get("COHERE_PROCESSOR_DIR", "CohereLabs/cohere-transcribe-2.0")


@pytest.fixture(scope="module")
def processor():
    return AutoProcessor.from_pretrained(PROCESSOR_SOURCE)


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    config = CohereAsrV2Config(
        encoder_config={
            "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
            "intermediate_size": 128, "num_mel_bins": 128, "subsampling_factor": 8,
            "subsampling_conv_channels": 16, "conv_kernel_size": 9, "qk_norm": True,
        },
        decoder_config={
            "vocab_size": 16384, "hidden_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "intermediate_size": 128, "max_position_embeddings": 512,
            "pad_token_id": 2, "bos_token_id": 4, "eos_token_id": 3, "encoder_hidden_size": 64,
        },
        alignment_head_config={
            "word_timestamp_layer": 0, "word_boundary_layer": 1, "hidden_size": 16,
            "vocab_size": 14965,
        },
        vocab_size=16384, pad_token_id=2, bos_token_id=4, eos_token_id=3,
        decoder_start_token_id=13764, tie_word_embeddings=True,
    )
    model = CohereAsrV2ForConditionalGeneration(config)
    model.generation_config.decoder_start_token_id = 13764
    model.generation_config.eos_token_id = 3
    model.generation_config.pad_token_id = 2
    return model.eval()


def _scene(seconds: float, text: str, seed: int, teacher: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    audio = (0.05 * rng.standard_normal(int(seconds * SR))).astype(np.float32)
    scene = {"audio": audio, "text": text, "metadata": {}}
    if teacher:
        # Dry teacher audio is shorter than the reverberant student scene.
        scene["teacher_audio"] = audio[: int((seconds - 0.4) * SR)].copy()
    return scene


def test_family_and_language(processor) -> None:
    assert processor_family(processor) == COHERE_ASR_V2
    assert cohere_language_code("English") == "en"
    with pytest.raises(ValueError):
        cohere_language_code("Klingon")
    collator = build_collator(processor, SR, "English", mask_punctuation=False)
    assert isinstance(collator, CohereASRDataCollator)


def test_collator_labels_and_teacher_alignment(processor) -> None:
    collator = CohereASRDataCollator(processor, SR, "English")
    texts = ["Hello there, how are you?", "The quick brown fox jumps over the lazy dog."]
    # The second scene is past 30 s (a reverb tail on a 30 s clip): it must be cut, not chunked.
    batch = collator([_scene(3.0, texts[0], 0), _scene(COHERE_MAX_TRAIN_SECONDS + 1.5, texts[1], 1)])
    assert set(batch) == {
        "input_features", "attention_mask", "decoder_input_ids", "labels",
        "teacher_input_features", "teacher_attention_mask", "teacher_decoder_input_ids", "teacher_labels",
    }
    assert batch["input_features"].shape[0] == 2
    # Same transcript on both sides -> identical decoder inputs and labels.
    assert torch.equal(batch["labels"], batch["teacher_labels"])
    assert torch.equal(batch["decoder_input_ids"], batch["teacher_decoder_input_ids"])
    for row, text in enumerate(texts):
        supervised = batch["labels"][row][batch["labels"][row] != -100].tolist()
        assert supervised[-1] == processor.tokenizer.eos_token_id
        assert processor.tokenizer.decode(supervised, skip_special_tokens=True).strip() == text
        # labels[t] is the token after decoder_input_ids[t].
        ids = batch["decoder_input_ids"][row]
        labels = batch["labels"][row]
        positions = (labels != -100).nonzero().flatten()
        assert torch.equal(ids[positions[1:]], labels[positions[:-1]])


def test_student_trains_audio_side_only(tiny_model) -> None:
    model = tiny_model
    model.requires_grad_(False)
    for module in trainable_audio_modules(model):
        module.requires_grad_(True)
    trainable = {name.split(".")[1] for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"encoder", "multi_modal_projector"}


def test_distill_loss_zero_for_identical_inputs_and_backprops(processor, tiny_model, tmp_path) -> None:
    student = tiny_model
    student.requires_grad_(False)
    for module in trainable_audio_modules(student):
        module.requires_grad_(True)
    collator = CohereASRDataCollator(processor, SR, "English")
    scenes = [_scene(2.0, "One two three.", 3, teacher=False), _scene(4.0, "Four five six seven.", 4, teacher=False)]
    for scene in scenes:
        scene["teacher_audio"] = scene["audio"]  # clean anchor: same audio both sides
    batch = collator(scenes)
    trainer = DistillTrainer(
        model=student,
        args=TrainingArguments(output_dir=str(tmp_path), report_to="none", use_cpu=True),
        teacher_model=student,
        data_collator=collator,
    )
    student.eval()
    loss = trainer.compute_loss(student, dict(batch))
    assert torch.isfinite(loss)
    # The loss is cross-entropy to the teacher's soft targets (KL + teacher entropy), so with
    # identical inputs it equals the teacher's mean token entropy (up to feature dither).
    with torch.no_grad():
        inputs = {k: v for k, v in batch.items() if not k.startswith("teacher_") and k != "labels"}
        logits = student(**inputs).logits
        mask = batch["labels"] != -100
        logp = logits[mask].float().log_softmax(-1)
        entropy = -(logp.exp() * logp).sum(-1).mean()
    assert abs(loss.item() - entropy.item()) < 0.05

    # Different audio for the teacher: loss is positive and reaches the encoder.
    batch = collator([_scene(2.0, "One two three.", 5), _scene(4.0, "Four five six seven.", 6)])
    student.train()
    loss = trainer.compute_loss(student, dict(batch))
    assert loss.item() > 0
    loss.backward()
    grads = [p.grad for p in student.model.encoder.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)
    assert all(p.grad is None for p in student.model.decoder.parameters())
    student.zero_grad(set_to_none=True)


def test_transcribe_runs_and_joins_chunks(processor, tiny_model) -> None:
    scenes = [_scene(2.0, "", 7, teacher=False), _scene(40.0, "", 8, teacher=False)]
    texts = transcribe_batch(
        model=tiny_model, processor=processor, scenes=scenes, language="English",
        sample_rate=SR, max_new_tokens=4, device=torch.device("cpu"), model_dtype=torch.float32,
    )
    # One hypothesis per audio even though the 40 s clip is decoded as two chunks.
    assert len(texts) == 2 and all(isinstance(t, str) for t in texts)
    scored = transcribe_with_scores(
        tiny_model, processor, scenes, "English", SR, 4, torch.device("cpu"), torch.float32
    )
    assert len(scored) == 2
    assert scored[1]["tokens"] > scored[0]["tokens"] > 0  # two chunks' worth of tokens


def test_eval_schedule() -> None:
    callback = EvalScheduleCallback(first_steps=[300], every=900)
    steps = [s for s in range(1, 4000) if callback.is_scheduled(s, max_steps=3999)]
    assert steps == [300, 900, 1800, 2700, 3600, 3999]
    state = TrainerState()
    state.global_step, state.max_steps = 600, 3999
    control = callback.on_step_end(None, state, TrainerControl(should_evaluate=True, should_save=True))
    assert not control.should_evaluate and not control.should_save
    state.global_step = 900
    control = callback.on_step_end(None, state, TrainerControl())
    assert control.should_evaluate and control.should_save


def test_verify_kl_clean_is_zero_and_control_is_not(tiny_model, tmp_path) -> None:
    from scripts.verify_kl import clean_kl

    processor = AutoProcessor.from_pretrained(PROCESSOR_SOURCE)
    processor.feature_extractor.dither = 0.0
    collator = CohereASRDataCollator(processor, SR, "English")
    trainer = DistillTrainer(
        model=tiny_model,
        args=TrainingArguments(output_dir=str(tmp_path), report_to="none", use_cpu=True),
        teacher_model=tiny_model,
        data_collator=collator,
    )
    tiny_model.eval()
    group = [_scene(2.0 + i, f"Clip number {i} says something.", 20 + i, teacher=False) for i in range(4)]
    same = [{**c, "teacher_audio": c["audio"]} for c in group]
    kl, loss, entropy, _ = clean_kl(trainer, tiny_model, collator(same), None)
    assert abs(kl) < 1e-4 and loss > 0 and entropy > 0
    crossed = [{**c, "teacher_audio": group[(i + 1) % 4]["audio"]} for i, c in enumerate(group)]
    kl_control, *_ = clean_kl(trainer, tiny_model, collator(crossed), None)
    assert kl_control > 100 * max(abs(kl), 1e-6)


def test_select_supervised_lines_up_with_labels(processor) -> None:
    """The agreement check depends on this: position t of the selected logits predicts target t."""
    collator = CohereASRDataCollator(processor, SR, "English")
    batch = collator([_scene(2.0, "Alpha beta gamma.", 30, teacher=False), _scene(3.0, "Delta.", 31, teacher=False)])
    vocab = 16384
    # Fake logits that put all mass on the label at each position: perfect agreement only if
    # the selection uses the right shift for an encoder-decoder model.
    labels = batch["labels"]
    logits = torch.full((*labels.shape, vocab), -1e4)
    rows, cols = (labels != -100).nonzero(as_tuple=True)
    logits[rows, cols, labels[rows, cols]] = 0.0
    selected, targets = DistillTrainer.select_supervised(logits, labels, shift=0)
    assert (selected.argmax(-1) == targets).all()
    selected, targets = DistillTrainer.select_supervised(logits, labels, shift=1)
    assert (selected.argmax(-1) == targets).float().mean() < 0.5
