"""Offline unit tests for code-audit fixes and Tiro v3 upgrades."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoProcessor, TrainerControl, TrainerState, TrainingArguments

_TRAIN_SPEC = importlib.util.spec_from_file_location(
    "train_script", Path(__file__).resolve().parents[1] / "train.py"
)
assert _TRAIN_SPEC is not None and _TRAIN_SPEC.loader is not None
train_module = importlib.util.module_from_spec(_TRAIN_SPEC)
_TRAIN_SPEC.loader.exec_module(train_module)
from audio_utils.audio_types import Noise, SceneConfig, Speech
from audio_utils.make_scene import make_scene_components
from data_utils.data_collator import Qwen3ASRDataCollator
from data_utils.data_utils import (
    get_groups,
    read_audio,
    render_scene_from_recipe,
    sample_scene_recipe,
)
from data_utils.SceneDataset import SceneDataset
from eval_utils.transcribe import transcribe_batch, transcribe_with_scores
from scripts import build_speech_mix, evaluate_snr_wer, ingest_acoustic_rooms
from scripts.noise_eval_io import wav_bytes
from training_utils.distill_trainer import DistillTrainer
from training_utils.wer_callback import BandWERCallback

SR = 8000


def _wav_record(signal: np.ndarray, sr: int = SR) -> dict[str, Any]:
    return {"bytes": wav_bytes(signal, sr), "path": "fixture.wav"}


def _make_datasets(
    n_speech: int = 4,
    n_noise: int = 3,
    n_rirs: int = 5,
    noise_seconds: int = 10,
) -> tuple[Dataset, Dataset, Dataset]:
    rng = np.random.default_rng(123)
    speech = Dataset.from_list(
        [
            {
                "audio": _wav_record(rng.normal(0.0, 0.1, SR)),
                "id": f"utt_{i}",
                "text": f"speaker {i} says hello",
            }
            for i in range(n_speech)
        ]
    )
    noises = Dataset.from_list(
        [
            {
                "audio": _wav_record(rng.normal(0.0, 0.1, SR * noise_seconds)),
                "id": f"noise_{i}",
            }
            for i in range(n_noise)
        ]
    )
    rirs = Dataset.from_list(
        [
            {
                "audio": _wav_record(
                    np.r_[1.0, np.zeros(19), 0.15 + 0.05 * i, np.zeros(80)]
                ),
                "Room": "room_a",
                "Receiver Label": "rec_0",
                "Direct Path Length [m]": 0.0,
            }
            for i in range(n_rirs)
        ]
    )
    return speech, noises, rirs


class _DummyLogitsModel(nn.Module):
    """Minimal causal-LM-like module that records forwarded kwargs."""

    def __init__(self, vocab_size: int = 16, hidden: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, vocab_size, bias=False)
        self.last_kwargs: dict[str, Any] = {}

    def forward(self, **kwargs: Any) -> SimpleNamespace:
        self.last_kwargs = dict(kwargs)
        x = kwargs["inputs_embeds"]
        return SimpleNamespace(logits=self.proj(x))


def _make_trainer(
    tmp_path: Path,
    student: nn.Module,
    teacher: nn.Module,
    *,
    temperature: float = 1.0,
    ce_weight: float = 0.0,
) -> DistillTrainer:
    args = TrainingArguments(
        output_dir=str(tmp_path / "out"),
        use_cpu=True,
        bf16=False,
        fp16=False,
        report_to="none",
    )
    return DistillTrainer(
        model=student,
        args=args,
        teacher_model=teacher,
        temperature=temperature,
        ce_weight=ce_weight,
    )


def test_distill_trainer_dry_teacher_different_lengths_and_pops_labels(tmp_path: Path) -> None:
    torch.manual_seed(0)
    vocab = 12
    student = _DummyLogitsModel(vocab_size=vocab, hidden=6)
    teacher = _DummyLogitsModel(vocab_size=vocab, hidden=6)
    trainer = _make_trainer(tmp_path, student, teacher, temperature=1.0, ce_weight=0.0)

    # Student has 9 total tokens (5 audio prefix + 4 text); teacher has 6 (2 audio + 4 text).
    s_emb = torch.randn(2, 9, 6)
    t_emb = torch.randn(2, 6, 6)
    s_labels = torch.tensor(
        [[-100, -100, -100, -100, -100, 1, 2, 3, 4], [-100, -100, -100, -100, -100, 5, 6, -100, -100]]
    )
    t_labels = torch.tensor(
        [[-100, -100, 1, 2, 3, 4], [-100, -100, 5, 6, -100, -100]]
    )

    inputs = {
        "inputs_embeds": s_emb,
        "labels": s_labels,
        "teacher_inputs_embeds": t_emb,
        "teacher_labels": t_labels,
    }
    loss, outputs = trainer.compute_loss(student, inputs, return_outputs=True)

    assert "labels" not in student.last_kwargs
    assert "labels" not in teacher.last_kwargs
    assert outputs.logits.shape == (2, 9, vocab)

    # Exact reference fp32 cross-entropy H(p_T, p_S) over the 6 supervised tokens.
    s_mask = s_labels[:, 1:] != -100
    t_mask = t_labels[:, 1:] != -100
    s_ref = student.proj(s_emb)[:, :-1][s_mask].float()
    t_ref = teacher.proj(t_emb)[:, :-1][t_mask].float()
    expected = -(t_ref.softmax(-1) * s_ref.log_softmax(-1)).sum() / 6.0
    assert torch.allclose(loss, expected, atol=1e-6)

    # Exact GA token weighting via num_items_in_batch (prevents 2x inflation).
    loss_ga2 = trainer.compute_loss(student, inputs, num_items_in_batch=12)
    assert torch.allclose(loss_ga2, expected * 0.5, atol=1e-6)

    # Multi-GPU DDP: average_tokens_across_devices scales back up by num_processes.
    trainer.accelerator = SimpleNamespace(num_processes=4, parallelism_config=None)
    loss_ddp4 = trainer.compute_loss(student, inputs, num_items_in_batch=24)
    assert torch.allclose(loss_ddp4, expected, atol=1e-6)


def test_distill_trainer_ce_weight_and_zero_mask_safety(tmp_path: Path) -> None:
    torch.manual_seed(1)
    student = _DummyLogitsModel(vocab_size=10, hidden=4)
    teacher = _DummyLogitsModel(vocab_size=10, hidden=4)
    trainer = _make_trainer(tmp_path, student, teacher, temperature=1.0, ce_weight=0.25)

    s_emb = torch.randn(1, 5, 4)
    t_emb = torch.randn(1, 5, 4)
    labels = torch.tensor([[-100, -100, 2, 5, 7]])
    inputs = {
        "inputs_embeds": s_emb,
        "labels": labels,
        "teacher_inputs_embeds": t_emb,
        "teacher_labels": labels,
    }
    loss = trainer.compute_loss(student, inputs)

    mask = labels[:, 1:] != -100
    s_ref = student.proj(s_emb)[:, :-1][mask].float()
    t_ref = teacher.proj(t_emb)[:, :-1][mask].float()
    kl_ref = -(t_ref.softmax(-1) * s_ref.log_softmax(-1)).sum() / 3.0
    ce_ref = F.cross_entropy(s_ref, labels[:, 1:][mask], reduction="mean")
    assert torch.allclose(loss, 0.75 * kl_ref + 0.25 * ce_ref, atol=1e-6)

    # Zero supervised tokens must not produce NaN.
    all_masked = torch.full((1, 5), -100, dtype=torch.long)
    zero_loss = trainer.compute_loss(
        student,
        {
            "inputs_embeds": s_emb,
            "labels": all_masked,
            "teacher_inputs_embeds": t_emb,
            "teacher_labels": all_masked,
        },
    )
    assert torch.isfinite(zero_loss) and float(zero_loss.detach()) == 0.0

    # Mismatched counts must fail fast with a clear error.
    with pytest.raises(ValueError, match="differ"):
        trainer.compute_loss(
            student,
            {
                "inputs_embeds": s_emb,
                "labels": torch.tensor([[-100, -100, 2, 5, 7]]),
                "teacher_inputs_embeds": t_emb,
                "teacher_labels": torch.tensor([[-100, -100, 2, -100, -100]]),
            },
        )


def test_make_scene_intermittent_noise_guard_is_opt_in_and_prevents_speech_crushing() -> None:
    rng = np.random.default_rng(7)
    # 0.5s speech followed by 0.5s silence.
    speech_stem = np.r_[rng.normal(0.0, 0.15, SR // 2), np.zeros(SR // 2)]
    # Sparse transient noise: silent during speech, loud spike during trailing silence.
    noise_stem = np.zeros(SR * 2, dtype=np.float64)
    noise_stem[int(0.75 * SR) : int(0.80 * SR)] = 1.0
    rir = np.r_[1.0, np.zeros(31)]

    # Default (clamp_intermittent_noise=False) preserves legacy eval behavior.
    _, _, legacy_meta = make_scene_components(
        speech=Speech(stem=speech_stem, rir=rir, distance=0.0),
        noises=[Noise(stem=noise_stem, rir=rir, distance=0.0, offset_ms=0.0)],
        config=SceneConfig(sr=SR, target_snr_db=0.0, pink_db=50.0),
        rng=np.random.default_rng(0),
        rng_seed=0,
    )
    assert "noise_gain_clamped" not in legacy_meta
    assert legacy_meta["clipping_scale"] < 1e-4

    # Opt-in guard prevents gain explosion and keeps speech above the mel floor.
    mix, final_speech, meta = make_scene_components(
        speech=Speech(stem=speech_stem, rir=rir, distance=0.0),
        noises=[Noise(stem=noise_stem, rir=rir, distance=0.0, offset_ms=0.0)],
        config=SceneConfig(sr=SR, target_snr_db=0.0, pink_db=50.0),
        rng=np.random.default_rng(0),
        rng_seed=0,
        clamp_intermittent_noise=True,
    )
    assert np.isfinite(mix).all()
    assert meta.get("noise_gain_clamped") is True
    assert meta["clipping_scale"] > 1e-2
    assert np.max(np.abs(final_speech)) > 1e-3


def test_scene_rendering_dry_reverb_full_offset_moving_and_snr_bands() -> None:
    speech, noises, rirs = _make_datasets(n_speech=6, n_noise=3, n_rirs=5, noise_seconds=10)
    groups = get_groups(rirs, min_rirs=3)

    # Dry teacher returns exact anechoic speech; reverb teacher matches clipping_scale.
    recipe = sample_scene_recipe(
        0, noises, groups, np.random.default_rng(1), number_of_noises=2, full_noise_offset=True
    )
    assert recipe.offset_fractions is not None
    dry_scene = render_scene_from_recipe(
        recipe, speech, noises, rirs, SR, teacher=True, teacher_mode="dry"
    )
    reverb_scene = render_scene_from_recipe(
        recipe, speech, noises, rirs, SR, teacher=True, teacher_mode="reverb"
    )
    dry_speech, _ = read_audio(speech[0]["audio"])
    np.testing.assert_allclose(dry_scene["teacher_audio"], dry_speech)
    assert len(reverb_scene["teacher_audio"]) == len(reverb_scene["audio"])
    assert len(dry_scene["teacher_audio"]) < len(dry_scene["audio"])

    # Full-clip noise offsets span beyond the old 3000 ms cap on 10s noise clips.
    offsets = []
    for seed in range(25):
        r = sample_scene_recipe(
            0, noises, groups, np.random.default_rng(seed), 2, full_noise_offset=True
        )
        rendered = render_scene_from_recipe(r, speech, noises, rirs, SR)
        offsets.extend(n["offset_ms"] for n in rendered["metadata"]["noises"])
    assert max(offsets) > 5000.0

    # Low-SNR-tilted bands concentrate draws in [-5, 6].
    bands = [[-5.0, 6.0, 0.70], [6.0, 14.0, 0.20], [14.0, 24.0, 0.10]]
    rng = np.random.default_rng(0)
    draws = [
        sample_scene_recipe(0, noises, groups, rng, 2, snr_bands=bands).target_snr_db
        for _ in range(200)
    ]
    low_share = sum(-5.0 <= x <= 6.0 for x in draws) / len(draws)
    assert low_share > 0.55

    # Moving talker via SceneDataset.
    ds = SceneDataset(
        speech_ds=speech,
        noise_ds=noises,
        rir_ds=rirs,
        base_seed=42,
        sample_rate=SR,
        number_of_noises=2,
        clean_probability=0.0,
        teacher=True,
        teacher_mode="dry",
        full_noise_offset=True,
        moving_probability=1.0,
        clamp_intermittent_noise=True,
    )
    item = ds[0]
    assert item["text"] == speech[0]["text"]
    assert item["metadata"]["moving"] is True
    np.testing.assert_allclose(item["teacher_audio"], dry_speech)


def test_read_audio_stereo_downmix_and_get_groups_min_rirs() -> None:
    stereo = np.column_stack([np.ones(200, dtype=np.float32), np.full(200, 3.0, dtype=np.float32)])
    buf = io.BytesIO()
    sf.write(buf, stereo, SR, format="WAV", subtype="FLOAT")
    mono, sr = read_audio({"bytes": buf.getvalue(), "path": "stereo.wav"})
    assert sr == SR
    assert mono.ndim == 1
    np.testing.assert_allclose(mono, np.full(200, 2.0), atol=1e-6)

    rir_ds = Dataset.from_list(
        [
            {"Room": "small", "Receiver Label": "r0"},
            {"Room": "small", "Receiver Label": "r0"},
            {"Room": "big", "Receiver Label": "r0"},
            {"Room": "big", "Receiver Label": "r0"},
            {"Room": "big", "Receiver Label": "r0"},
        ]
    )
    filtered = get_groups(rir_ds, min_rirs=3)
    assert "small" not in filtered
    assert list(filtered["big"]["r0"]) == [2, 3, 4]


def test_wer_callback_resume_guard_and_log_history_and_cache_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenes = [
        {"audio": np.zeros(SR, dtype=np.float32), "text": "hello world", "metadata": {"final_snr_db": 5.0}}
    ]
    cb = BandWERCallback(
        dataset=scenes,
        processor=None,
        language="English",
        sample_rate=SR,
        num_examples=1,
        batch_size=1,
        max_new_tokens=16,
    )
    monkeypatch.setattr(cb, "_transcribe", lambda model, args=None: ["hello world"])

    args = TrainingArguments(output_dir=str(tmp_path / "run"), use_cpu=True, report_to="none")
    control = TrainerControl()

    # Step 0 writes step-00000.jsonl.
    cb.on_train_begin(args, TrainerState(global_step=0), control, model=object())
    step0_file = tmp_path / "run" / "band_wer" / "step-00000.jsonl"
    assert step0_file.exists()
    original = step0_file.read_text(encoding="utf-8")

    # Resuming at step 300 must NOT overwrite step-00000.jsonl.
    monkeypatch.setattr(cb, "_transcribe", lambda model, args=None: ["changed"])
    cb.on_train_begin(args, TrainerState(global_step=300), control, model=object())
    assert step0_file.read_text(encoding="utf-8") == original

    # on_evaluate populates metrics AND updates the matching log_history record.
    state = TrainerState(global_step=300, log_history=[{"eval_loss": 0.2, "step": 300}])
    metrics: dict[str, float] = {}
    cb.on_evaluate(args, state, control, metrics=metrics, model=object())
    assert "eval_wer_all" in metrics
    assert state.log_history[-1]["eval_wer_all"] == metrics["eval_wer_all"]

    # Validation cache key responds to dataset/scene changes.
    base_cfg = train_module.load_config(Path("configs/train_v3.toml"))
    path_a = train_module.validation_cache_path(
        ".hf_cache", 1, base_cfg["datasets"], base_cfg["scene"], base_cfg["validation"]
    )
    changed_datasets = {**base_cfg["datasets"], "speech_validation_parquet": "/other/val.parquet"}
    path_b = train_module.validation_cache_path(
        ".hf_cache", 1, changed_datasets, base_cfg["scene"], base_cfg["validation"]
    )
    assert path_a != path_b


def test_collator_asr_text_first_boundary_currency_and_trailing_eos() -> None:
    processor = AutoProcessor.from_pretrained("Qwen/Qwen3-ASR-1.7B-hf", cache_dir=".hf_cache")
    collator = Qwen3ASRDataCollator(processor, 16000, "English", mask_punctuation=True)
    tokenizer = processor.tokenizer

    # Literal <asr_text> inside transcript must not mask earlier words; $ and % survive.
    feature = {
        "audio": np.zeros(16000, dtype=np.float32),
        "text": "cost $5 and 10% <asr_text> after",
        "metadata": {},
    }
    batch = collator([feature])
    labels = batch["labels"][0]
    input_ids = batch["input_ids"][0]
    kept = labels[labels != -100]
    decoded = tokenizer.decode(kept, skip_special_tokens=True)
    assert "cost" in decoded
    assert "$" in decoded
    assert "%" in decoded

    # Tokens after the first EOS (<|im_end|>) must be masked to -100.
    eos_id = tokenizer.eos_token_id
    eos_positions = (input_ids == eos_id).nonzero().squeeze(-1).tolist()
    assert eos_id in kept.tolist()
    if eos_positions:
        last_assistant_eos = [p for p in eos_positions if labels[p].item() == eos_id][0]
        assert (labels[last_assistant_eos + 1 :] == -100).all()


def test_build_speech_mix_speaker_split_and_caps_and_none_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    domains = ["libritts_r"] * 12 + ["vctk"] * 12
    ids = (
        [f"libritts_r/spk{i // 3}_100_{i}_0" for i in range(12)]
        + [f"vctk/p{225 + i // 4}_{i % 2:03d}_mic{1 + (i % 2)}" for i in range(12)]
    )
    held, remaining, counts = build_speech_mix.split_validation_indices(
        domains, ids, validation_per_domain=4, seed=0
    )
    assert counts["libritts_r"] <= 4 and counts["vctk"] <= 4
    held_speakers = {build_speech_mix.speaker_key(domains[i], ids[i]) for i in held}
    train_speakers = {build_speech_mix.speaker_key(domains[i], ids[i]) for i in remaining}
    assert held_speakers.isdisjoint(train_speakers)

    # Cap distribution is independent of --num-proc, and non-positive caps are rejected.
    for cap in (1, 5, 17, 100):
        for n_groups in (1, 3, 8, 16):
            caps = build_speech_mix.distribute_caps(cap, n_groups)
            assert sum(caps) == cap
    with pytest.raises(ValueError, match="positive"):
        build_speech_mix.parse_sources(["vctk:0"])

    # None transcript yields empty string rather than literal "None".
    monkeypatch.setattr(
        build_speech_mix,
        "stream",
        lambda name, cache_dir, files: iter(
            [{"audio": {"bytes": b"x"}, "text_normalized": None, "id": "1"}]
        ),
    )
    rows = list(build_speech_mix.records("libritts_r", Path(".hf_cache"), ["f.parquet"]))
    assert rows == [(b"x", "", "1")]


def test_transcribe_inf_entropy_guard_and_beam_kwargs() -> None:
    class _FakeInputs(dict):
        def to(self, device: Any, dtype: Any) -> "_FakeInputs":
            return self

    class _FakeProcessor:
        def apply_transcription_request(self, **kwargs: Any) -> _FakeInputs:
            return _FakeInputs({"input_ids": torch.tensor([[1, 2]])})

        def batch_decode(self, ids: Any, **kwargs: Any) -> list[str]:
            return ["hello"]

        def extract_transcription(self, text: str) -> str:
            return text

    class _FakeModel:
        generation_config = SimpleNamespace(eos_token_id=9, pad_token_id=0)

        def __init__(self) -> None:
            self.last_gen_kwargs: dict[str, Any] = {}

        def generate(self, **kwargs: Any) -> Any:
            self.last_gen_kwargs = dict(kwargs)
            if kwargs.get("return_dict_in_generate"):
                scores = (torch.tensor([[0.0, float("-inf"), -1.0, float("-inf")]]),)
                return SimpleNamespace(sequences=torch.tensor([[1, 2, 0]]), scores=scores)
            return torch.tensor([[1, 2, 3]])

    model = _FakeModel()
    proc = _FakeProcessor()
    scenes = [{"audio": np.zeros(100, dtype=np.float32)}]

    scored = transcribe_with_scores(
        model, proc, scenes, "English", 16000, 8, torch.device("cpu"), torch.float32
    )
    assert np.isfinite(scored[0]["mean_entropy"])
    assert np.isfinite(scored[0]["max_entropy"])

    out = transcribe_batch(
        model,
        proc,
        scenes,
        "English",
        16000,
        8,
        torch.device("cpu"),
        torch.float32,
        num_beams=3,
        no_repeat_ngram_size=8,
    )
    assert out == ["hello"]
    assert model.last_gen_kwargs["num_beams"] == 3
    assert model.last_gen_kwargs["no_repeat_ngram_size"] == 8


def test_ingest_default_float_eval_revision_and_train_v3_config() -> None:
    args = ingest_acoustic_rooms.parse_args([])
    assert args.subtype == "FLOAT"
    assert evaluate_snr_wer.parse_args(["--revision", "abc123"]).revision == "abc123"

    v3 = train_module.load_config(Path("configs/train_v3.toml"))
    assert v3["model"]["model_id"] == "Musci-research/Musci-ASR-qwen-1019-hf"
    assert v3["objective"]["distill"] is True
    assert v3["objective"]["teacher_mode"] == "dry"
    assert v3["objective"]["mask_punctuation"] is False
    assert v3["scene"]["full_noise_offset"] is True
    assert v3["scene"]["clamp_intermittent_noise"] is True
    assert "overlap_probability" not in v3["scene"]
    assert v3["scene"]["moving_probability"] > 0.0
    assert len(v3["scene"]["snr_bands"]) == 3
