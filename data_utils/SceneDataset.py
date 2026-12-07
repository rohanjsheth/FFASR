from collections.abc import Mapping, Sequence

from datasets import Dataset as HFDataset
from data_utils.data_utils import (
    RIRIndex,
    RenderedScene,
    TeacherMode,
    get_groups,
    render_scene_from_recipe,
    render_clean_scene,
    sample_scene_recipe,
)
from torch.utils.data import Dataset
import numpy as np


class SceneDataset(Dataset):
    def __init__(
        self,
        speech_ds: HFDataset,
        noise_ds: HFDataset,
        rir_ds: HFDataset,
        base_seed: int,
        sample_rate: int,
        number_of_noises: int = 2,
        clean_probability: float = 0.25,
        teacher: bool = False,
        teacher_mode: TeacherMode = "reverb",
        snr_bands: Sequence[Sequence[float]] | None = None,
        full_noise_offset: bool = False,
        moving_probability: float = 0.0,
        clamp_intermittent_noise: bool = False,
        clean_anchor_ds: HFDataset | None = None,
        clean_anchor_probability: float = 0.0,
        clip_probability: float = 0.0,
        band_limit_probability: float = 0.0,
        noise_source_weights: Mapping[str, float] | None = None,
    ) -> None:
        if teacher_mode not in ("dry", "reverb"):
            raise ValueError(f"Unknown teacher_mode {teacher_mode!r}; expected 'dry' or 'reverb'")
        if not 0.0 <= moving_probability <= 1.0:
            raise ValueError(f"moving_probability must be in [0, 1], got {moving_probability}")
        if not 0.0 <= clean_anchor_probability <= 1.0:
            raise ValueError(
                f"clean_anchor_probability must be in [0, 1], got {clean_anchor_probability}"
            )
        if clean_probability + clean_anchor_probability > 1.0:
            raise ValueError(
                f"clean_probability ({clean_probability}) + clean_anchor_probability "
                f"({clean_anchor_probability}) must be <= 1.0"
            )
        if min(clip_probability, band_limit_probability) < 0.0 or (
            clip_probability + band_limit_probability > 1.0
        ):
            raise ValueError(
                f"clip_probability ({clip_probability}) and band_limit_probability "
                f"({band_limit_probability}) must be >= 0 and sum to <= 1.0"
            )
        if clean_anchor_probability > 0.0 and (clean_anchor_ds is None or len(clean_anchor_ds) == 0):
            raise ValueError(
                "clean_anchor_ds must be a non-empty dataset when clean_anchor_probability > 0"
            )

        self._speech_ds = speech_ds
        self._noise_ds = noise_ds
        self._rir_ds = rir_ds
        self._groups: RIRIndex = get_groups(rir_ds, min_rirs=1 + number_of_noises)
        if not self._groups:
            raise ValueError(
                f"No (Room, Receiver Label) group has at least {1 + number_of_noises} RIRs"
            )
        self._base_seed = base_seed
        self._sample_rate = sample_rate
        self._number_of_noises = number_of_noises
        self._epoch = 0
        self._clean_probability = clean_probability
        self._teacher = teacher
        self._teacher_mode: TeacherMode = teacher_mode
        self._snr_bands = snr_bands
        self._full_noise_offset = full_noise_offset
        self._moving_probability = moving_probability
        self._clamp_intermittent_noise = clamp_intermittent_noise
        self._clean_anchor_ds = clean_anchor_ds
        self._clean_anchor_probability = clean_anchor_probability
        # Fractions of the noisy scenes, not of all samples; clean and anchor rows stay clean.
        self._clip_probability = clip_probability
        self._band_limit_probability = band_limit_probability
        # Without weights every noise row is equally likely (v4 behaviour). With them, a
        # source is drawn by weight first, so a small pool (babble) can be rare or common
        # regardless of how many rows it has.
        self._noise_pools = None
        self._noise_pool_probabilities = None
        if noise_source_weights:
            sources = np.asarray(noise_ds["source"])
            names = sorted(noise_source_weights)
            weights = np.asarray([float(noise_source_weights[n]) for n in names])
            if (weights <= 0).any():
                raise ValueError(f"noise_source_weights must be positive: {noise_source_weights}")
            pools = [np.flatnonzero(sources == name) for name in names]
            missing = [name for name, pool in zip(names, pools) if pool.size == 0]
            if missing:
                raise ValueError(f"noise_source_weights name sources with no rows: {missing}")
            self._noise_pools = tuple(pools)
            self._noise_pool_probabilities = weights / weights.sum()

    def __len__(self) -> int:
        return len(self._speech_ds)

    def __getitem__(self, idx: int) -> RenderedScene:
        seed = np.random.SeedSequence([self._base_seed, self._epoch, idx])
        rng = np.random.default_rng(seed)

        draw = rng.random()
        if draw < self._clean_probability:
            scene = render_clean_scene(idx, self._speech_ds, self._sample_rate)
            if self._teacher:
                scene["teacher_audio"] = scene["audio"]
            return scene

        if draw < self._clean_probability + self._clean_anchor_probability:
            assert self._clean_anchor_ds is not None
            anchor_idx = int(rng.integers(len(self._clean_anchor_ds)))
            scene = render_clean_scene(anchor_idx, self._clean_anchor_ds, self._sample_rate)
            scene["metadata"]["info"] = "clean_anchor"
            scene["metadata"]["anchor_index"] = anchor_idx
            if self._teacher:
                scene["teacher_audio"] = scene["audio"]
            return scene

        recipe = sample_scene_recipe(
            idx,
            self._noise_ds,
            self._groups,
            rng,
            self._number_of_noises,
            snr_bands=self._snr_bands,
            full_noise_offset=self._full_noise_offset,
            moving_probability=self._moving_probability,
            clip_probability=self._clip_probability,
            band_limit_probability=self._band_limit_probability,
            noise_pools=self._noise_pools,
            noise_pool_probabilities=self._noise_pool_probabilities,
        )
        return render_scene_from_recipe(
            recipe,
            self._speech_ds,
            self._noise_ds,
            self._rir_ds,
            self._sample_rate,
            teacher=self._teacher,
            teacher_mode=self._teacher_mode,
            clamp_intermittent_noise=self._clamp_intermittent_noise,
        )

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch
