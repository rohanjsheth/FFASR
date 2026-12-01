from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from . import audio_mixing as am
from .audio_types import FloatArray, Noise, Speech, SceneConfig
import numpy as np

# Floor active-speech noise power at -20 dB of full-clip noise power so a
# sparse/intermittent noise clip that happens to be silent during active speech
# cannot blow up gain `g` and crush the speech waveform during clipping.
_INTERMITTENT_NOISE_FLOOR_RATIO = 1e-2


def _convolve_speech(
    speech: Speech,
    sr: int,
    speech_end_rir: FloatArray | None = None,
    speech_end_distance: float | None = None,
) -> FloatArray:
    room_speech = am.convolve(speech.stem, speech.rir, speech.distance, sr)
    if speech_end_rir is None:
        return room_speech

    end_distance = speech.distance if speech_end_distance is None else speech_end_distance
    room_speech_end = am.convolve(speech.stem, speech_end_rir, end_distance, sr)
    length = max(len(room_speech), len(room_speech_end))
    if len(room_speech) < length:
        room_speech = np.pad(room_speech, (0, length - len(room_speech)))
    if len(room_speech_end) < length:
        room_speech_end = np.pad(room_speech_end, (0, length - len(room_speech_end)))
    # Smooth raised-cosine crossfade from initial position to final position.
    alpha = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, length, dtype=np.float64)))
    return (1.0 - alpha) * room_speech + alpha * room_speech_end


def make_scene_components(
    speech: Speech,
    noises: Sequence[Noise],
    config: SceneConfig,
    rng: np.random.Generator,
    rng_seed: int,
    speech_end_rir: FloatArray | None = None,
    speech_end_distance: float | None = None,
    clamp_intermittent_noise: bool = False,
) -> tuple[FloatArray, FloatArray, dict[str, Any]]:
    if not noises:
        raise ValueError("At least one noise source is required")

    sr = config.sr

    speech_drr_db = am.drr_db(speech.rir, sr, speech.distance)
    room_speech = _convolve_speech(
        speech,
        sr,
        speech_end_rir=speech_end_rir,
        speech_end_distance=speech_end_distance,
    )

    room_noises = []
    noise_drrs_db = []

    for noise in noises:
        noise_drrs_db.append(am.drr_db(noise.rir, sr, noise.distance))
        stem = am.normalize_rms(noise.stem)
        warmup = len(noise.rir) - 1
        resized_noise = am.loop_to_length(
            stem,
            warmup + len(room_speech),
            noise.offset_ms,
            sr,
        )
        room_noise = am.convolve(resized_noise, noise.rir, noise.distance, sr)
        room_noise = room_noise[warmup : warmup + len(room_speech)]

        room_noises.append(room_noise)

    total_room_noise = np.sum(room_noises, axis=0)

    speech_mask = am.active_speech_mask(room_speech, sr)

    p_speech_active = am.signal_power(room_speech, speech_mask)
    noise_gain_clamped = False
    if clamp_intermittent_noise:
        p_noise_active = am.signal_power(total_room_noise, speech_mask)
        p_noise_full = float(np.mean(total_room_noise**2))
        noise_floor = _INTERMITTENT_NOISE_FLOOR_RATIO * p_noise_full
        if p_noise_full <= am.EPS:
            g = 0.0
        elif p_noise_active < noise_floor:
            noise_gain_clamped = True
            effective_snr_db = 10.0 * np.log10(p_speech_active / (noise_floor + am.EPS))
            g = float(10.0 ** ((effective_snr_db - config.target_snr_db) / 20.0))
        else:
            g = float(
                am.noise_gain_for_snr(
                    room_speech,
                    total_room_noise,
                    config.target_snr_db,
                    speech_mask,
                )
            )
    else:
        g = float(
            am.noise_gain_for_snr(
                room_speech,
                total_room_noise,
                config.target_snr_db,
                speech_mask,
            )
        )

    scaled_noise = total_room_noise * g

    g_p = np.sqrt(p_speech_active) * (10 ** (-config.pink_db / 20))
    pink = g_p * am.pink_noise(len(room_speech), rng)

    noise_component = scaled_noise + pink
    mixture = room_speech + noise_component

    final_mix, final_speech, final_noise, scale, clipped = am.prevent_clipping(
        mixture,
        room_speech,
        noise_component,
    )

    final_snr_db = am.measure_snr_db(final_speech, final_noise, speech_mask)

    metadata: dict[str, Any] = {
        **asdict(config),
        "rng_seed": rng_seed,
        "final_snr_db": float(final_snr_db),
        "speech_drr_db": float(speech_drr_db),
        "noises": [
            {"drr_db": float(drr), "offset_ms": float(noise.offset_ms)}
            for drr, noise in zip(noise_drrs_db, noises)
        ],
        "clipping_scale": float(scale),
        "clipped": bool(clipped),
    }
    if noise_gain_clamped:
        metadata["noise_gain_clamped"] = True
    if speech_end_rir is not None:
        metadata["moving"] = True
        end_distance = speech.distance if speech_end_distance is None else speech_end_distance
        metadata["speech_end_drr_db"] = float(am.drr_db(speech_end_rir, sr, end_distance))

    return final_mix, final_speech, metadata


def make_scene(
    speech: Speech,
    noises: Sequence[Noise],
    config: SceneConfig,
    rng: np.random.Generator,
    rng_seed: int,
) -> tuple[FloatArray, dict[str, Any]]:
    final_mix, _, metadata = make_scene_components(
        speech=speech,
        noises=noises,
        config=config,
        rng=rng,
        rng_seed=rng_seed,
    )
    return final_mix, metadata
