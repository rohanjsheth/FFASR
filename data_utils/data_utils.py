from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from datasets import Dataset
from datasets.utils.file_utils import xopen
from scipy.signal import resample_poly
import numpy as np
import numpy.typing as npt
import io, soundfile as sf
from audio_utils.audio_mixing import band_limit, clip
from audio_utils.audio_types import FloatArray, Speech, Noise, SceneConfig
from audio_utils.make_scene import make_scene_components


RIRIndex = dict[str, dict[str, npt.NDArray[np.intp]]]
TeacherMode = Literal["dry", "reverb"]
Distortion = Literal["clip", "band_limit"]

# Severity ranges for the student-only distortions, sized from the URGENT2024 test split:
# clipped clips have up to ~14% of samples at the peak, and band-limited clips are mostly
# cut at ~4 kHz (8 kHz rate) with a minority at ~3.5 kHz (7 kHz rate).
CLIPPED_FRACTION_RANGE = (0.005, 0.15)
BAND_LIMIT_RATES = (8000, 7000)
BAND_LIMIT_RATE_WEIGHTS = (0.8, 0.2)


class RenderedScene(TypedDict, total=False):
    audio: FloatArray
    text: str
    metadata: dict[str, Any]
    teacher_audio: FloatArray


@dataclass(frozen=True, slots=True)
class SceneRecipe:
    speech_index: int
    room: str
    receiver: str
    speech_rir_index: int
    noise_indices: tuple[int, ...]
    noise_rir_indices: tuple[int, ...]
    offsets_ms: tuple[float, ...]
    number_of_noises: int
    target_snr_db: float
    pink_db: float
    rng_seed: int
    offset_fractions: tuple[float, ...] | None = None
    speech_end_rir_index: int | None = None
    distortion: Distortion | None = None
    clipped_fraction: float = 0.0
    band_limit_sr: int = 0


def _to_mono(audio: FloatArray) -> FloatArray:
    if audio.ndim > 1:
        return np.asarray(audio.mean(axis=1), dtype=np.float64)
    return audio


def read_audio(audio_record: dict[str, Any] | str) -> tuple[FloatArray, int]:
    if isinstance(audio_record, dict) and audio_record.get("bytes") is not None:
        audio, sr = sf.read(io.BytesIO(audio_record["bytes"]), dtype="float64")
        return _to_mono(audio), sr

    path = audio_record if isinstance(audio_record, str) else audio_record.get("path")
    if not path:
        raise ValueError("Audio record has neither bytes nor a path")

    with xopen(path, "rb") as audio_file:
        audio, sr = sf.read(audio_file, dtype="float64")
        return _to_mono(audio), sr


def audio_duration_seconds(audio_record: dict[str, Any] | str) -> float:
    if isinstance(audio_record, dict) and audio_record.get("bytes") is not None:
        info = sf.info(io.BytesIO(audio_record["bytes"]))
    else:
        path = audio_record if isinstance(audio_record, str) else audio_record.get("path")
        if not path:
            raise ValueError("Audio record has neither bytes nor a path")
        with xopen(path, "rb") as audio_file:
            info = sf.info(audio_file)
    return info.frames / info.samplerate


def resample(audio: FloatArray, input_sr: int, global_sr: int) -> FloatArray:
    if input_sr == global_sr:
        return audio
    return resample_poly(audio, global_sr, input_sr)


def read_and_resample(audio_record: dict[str, Any] | str, global_sr: int) -> FloatArray:
    audio, audio_sr = read_audio(audio_record)
    resampled = resample(audio, audio_sr, global_sr)
    return resampled


def sample_key(mapping, rng):
    keys = tuple(mapping)
    return keys[rng.integers(len(keys))]


def get_groups(rir_ds: Dataset, min_rirs: int = 1) -> RIRIndex:
    if min_rirs < 1:
        raise ValueError(f"min_rirs must be >= 1, got {min_rirs}")

    metadata_df = rir_ds.select_columns(
        ["Room", "Receiver Label"]
    ).to_pandas()

    flat_groups = metadata_df.groupby(
        ["Room", "Receiver Label"]
    ).indices

    groups: RIRIndex = {}

    for (room, receiver), row_indices in flat_groups.items():
        if len(row_indices) < min_rirs:
            continue
        groups.setdefault(room, {})[receiver] = row_indices

    return groups


def _sample_target_snr(
    rng: np.random.Generator,
    snr_bands: Sequence[Sequence[float]] | None,
) -> float:
    if not snr_bands:
        return float(rng.uniform(-2, 24))

    lows: list[float] = []
    highs: list[float] = []
    weights: list[float] = []
    for band in snr_bands:
        if len(band) != 3:
            raise ValueError(f"Each SNR band must be [low, high, weight], got {band!r}")
        low, high, weight = float(band[0]), float(band[1]), float(band[2])
        if low > high:
            raise ValueError(f"SNR band has low > high: {band!r}")
        if weight <= 0:
            raise ValueError(f"SNR band weight must be positive: {band!r}")
        lows.append(low)
        highs.append(high)
        weights.append(weight)

    probs = np.asarray(weights, dtype=np.float64)
    probs /= probs.sum()
    chosen = int(rng.choice(len(lows), p=probs))
    return float(rng.uniform(lows[chosen], highs[chosen]))


def _sample_pooled_noises(
    rng: np.random.Generator,
    pools: Sequence[npt.NDArray[np.intp]],
    probabilities: npt.NDArray[np.float64],
    count: int,
) -> tuple[int, ...]:
    """Pick `count` distinct noise rows: a source by weight, then a row uniformly within it."""
    if sum(len(pool) for pool in pools) < count:
        raise ValueError(f"Noise pools hold fewer than {count} rows")
    chosen: list[int] = []
    while len(chosen) < count:
        pool = pools[int(rng.choice(len(pools), p=probabilities))]
        index = int(pool[rng.integers(len(pool))])
        if index not in chosen:
            chosen.append(index)
    return tuple(chosen)


def sample_scene_recipe(
    speech_index: int,
    noise_ds: Dataset,
    groups: RIRIndex,
    rng: np.random.Generator,
    number_of_noises: int,
    *,
    snr_bands: Sequence[Sequence[float]] | None = None,
    full_noise_offset: bool = False,
    moving_probability: float = 0.0,
    clip_probability: float = 0.0,
    band_limit_probability: float = 0.0,
    noise_pools: Sequence[npt.NDArray[np.intp]] | None = None,
    noise_pool_probabilities: npt.NDArray[np.float64] | None = None,
) -> SceneRecipe:
    if not groups:
        raise ValueError("No (Room, Receiver Label) RIR groups available")

    room = sample_key(groups, rng)
    receiver = sample_key(groups[room], rng)

    rirs = groups[room][receiver]
    if len(rirs) < 1 + number_of_noises:
        raise ValueError(
            f"Group ({room!r}, {receiver!r}) has {len(rirs)} RIRs, "
            f"needs at least {1 + number_of_noises}"
        )

    use_moving = (
        moving_probability > 0.0
        and len(rirs) >= 2 + number_of_noises
        and float(rng.random()) < moving_probability
    )
    rir_count = (2 if use_moving else 1) + number_of_noises

    rir_indices = rng.choice(
        rirs,
        size=rir_count,
        replace=False,
    )

    speech_rir_index = int(rir_indices[0])
    if use_moving:
        speech_end_rir_index: int | None = int(rir_indices[1])
        noise_rir_indices = tuple(int(index) for index in rir_indices[2:])
    else:
        speech_end_rir_index = None
        noise_rir_indices = tuple(int(index) for index in rir_indices[1:])

    if noise_pools is None:
        noise_indices = tuple(
            int(index) for index in rng.choice(len(noise_ds), size=number_of_noises, replace=False)
        )
    else:
        assert noise_pool_probabilities is not None
        noise_indices = _sample_pooled_noises(
            rng, noise_pools, noise_pool_probabilities, number_of_noises
        )

    target_snr_db = _sample_target_snr(rng, snr_bands)
    if full_noise_offset:
        offset_fractions: tuple[float, ...] | None = tuple(
            float(frac) for frac in rng.uniform(0.0, 1.0, size=number_of_noises)
        )
        offsets_ms = tuple(0.0 for _ in range(number_of_noises))
    else:
        offset_fractions = None
        offsets_ms = tuple(
            float(offset)
            for offset in rng.uniform(0, 3000, size=number_of_noises)
        )
    pink_db = float(rng.uniform(35, 55))
    rng_seed = int(rng.integers(0, np.iinfo(np.int64).max))

    # Drawn after everything else, and only when enabled, so configs without distortions
    # consume the RNG exactly as before and render identical scenes.
    distortion: Distortion | None = None
    clipped_fraction = 0.0
    band_limit_sr = 0
    if clip_probability > 0.0 or band_limit_probability > 0.0:
        # At most one per scene: URGENT2024 never both clips and band-limits a clip.
        draw = float(rng.random())
        if draw < clip_probability:
            distortion = "clip"
            clipped_fraction = float(rng.uniform(*CLIPPED_FRACTION_RANGE))
        elif draw < clip_probability + band_limit_probability:
            distortion = "band_limit"
            band_limit_sr = int(rng.choice(BAND_LIMIT_RATES, p=BAND_LIMIT_RATE_WEIGHTS))

    return SceneRecipe(
        speech_index=speech_index,
        room=room,
        receiver=receiver,
        speech_rir_index=speech_rir_index,
        noise_indices=noise_indices,
        noise_rir_indices=noise_rir_indices,
        offsets_ms=offsets_ms,
        number_of_noises=number_of_noises,
        target_snr_db=target_snr_db,
        pink_db=pink_db,
        rng_seed=rng_seed,
        offset_fractions=offset_fractions,
        speech_end_rir_index=speech_end_rir_index,
        distortion=distortion,
        clipped_fraction=clipped_fraction,
        band_limit_sr=band_limit_sr,
    )


def render_scene_from_recipe(
    recipe: SceneRecipe,
    speech_ds: Dataset,
    noise_ds: Dataset,
    rir_ds: Dataset,
    sr: int,
    teacher: bool = False,
    teacher_mode: TeacherMode = "reverb",
    clamp_intermittent_noise: bool = False,
) -> RenderedScene:
    if teacher_mode not in ("dry", "reverb"):
        raise ValueError(f"Unknown teacher_mode {teacher_mode!r}; expected 'dry' or 'reverb'")

    speech_rec = speech_ds[recipe.speech_index]
    speech_rir_rec = rir_ds[recipe.speech_rir_index]
    noise_recs = [noise_ds[index] for index in recipe.noise_indices]
    noise_rir_recs = [rir_ds[index] for index in recipe.noise_rir_indices]

    speech = read_and_resample(speech_rec["audio"], sr)
    speech_rir = read_and_resample(speech_rir_rec["audio"], sr)
    noise_rirs = [read_and_resample(rec["audio"], sr) for rec in noise_rir_recs]
    noises = [read_and_resample(rec["audio"], sr) for rec in noise_recs]

    speech_end_rir = None
    speech_end_distance = None
    if recipe.speech_end_rir_index is not None:
        end_rir_rec = rir_ds[recipe.speech_end_rir_index]
        speech_end_rir = read_and_resample(end_rir_rec["audio"], sr)
        speech_end_distance = float(end_rir_rec["Direct Path Length [m]"])

    speech_source = Speech(
        stem=speech,
        rir=speech_rir,
        distance=float(speech_rir_rec["Direct Path Length [m]"]),
    )

    resolved_offsets_ms = (
        [
            float(frac * (len(stem) / sr * 1000.0))
            for stem, frac in zip(noises, recipe.offset_fractions, strict=True)
        ]
        if recipe.offset_fractions is not None
        else list(recipe.offsets_ms)
    )

    noise_sources = [
        Noise(
            stem=stem,
            rir=rir,
            distance=float(record["Direct Path Length [m]"]),
            offset_ms=offset_ms,
        )
        for stem, rir, record, offset_ms in zip(
            noises, noise_rirs, noise_rir_recs, resolved_offsets_ms, strict=True
        )
    ]

    config = SceneConfig(
        sr=sr,
        target_snr_db=recipe.target_snr_db,
        pink_db=recipe.pink_db,
    )

    text = speech_rec["text"]

    # make_scene_components uses this RNG only to generate reproducible pink noise.
    rng = np.random.default_rng(recipe.rng_seed)

    scene, final_speech, metadata = make_scene_components(
        speech=speech_source,
        noises=noise_sources,
        config=config,
        rng=rng,
        rng_seed=recipe.rng_seed,
        speech_end_rir=speech_end_rir,
        speech_end_distance=speech_end_distance,
        clamp_intermittent_noise=clamp_intermittent_noise,
    )

    # Student-only channel distortion, applied to the finished mix (URGENT2024 clips after
    # noise is added). Teacher audio below is never distorted.
    if recipe.distortion == "clip":
        scene = clip(scene, recipe.clipped_fraction)
        metadata["clipped_fraction"] = recipe.clipped_fraction
    elif recipe.distortion == "band_limit":
        scene = band_limit(scene, sr, recipe.band_limit_sr)
        metadata["band_limit_sr"] = recipe.band_limit_sr
    metadata["distortion"] = recipe.distortion

    if all("source" in rec for rec in noise_recs):
        metadata["noise_sources"] = [rec["source"] for rec in noise_recs]

    rendered: RenderedScene = {"audio": scene, "text": text, "metadata": metadata}

    if teacher:
        if teacher_mode == "dry":
            rendered["teacher_audio"] = speech
        else:
            # Reuse the clipped reverberant speech from make_scene_components so
            # amplitude matches the student mix and fftconvolve isn't run twice.
            rendered["teacher_audio"] = final_speech

    return rendered


def render_clean_scene(
    speech_index: int,
    speech_ds: Dataset,
    sr: int,
) -> RenderedScene:
    speech_rec = speech_ds[speech_index]
    audio = read_and_resample(speech_rec["audio"], sr)
    return {
        "audio": audio,
        "text": speech_rec["text"],
        "metadata": {
            "info": "clean"
        },
    }


    
