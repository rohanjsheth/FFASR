import numpy as np
from scipy.signal import fftconvolve

from .audio_types import BoolArray, FloatArray

EPS = 1e-12
c = 343


def direct_index(
    rir: FloatArray,
    distance: float,
    sr: int,
    window_ms: float = 1.0,
) -> int:
    """Find the direct arrival near the physically expected sample."""
    expected_idx = round(distance / c * sr)
    window_samples = round(sr * window_ms / 1000)

    start = max(0, expected_idx - window_samples)
    end = min(len(rir), expected_idx + window_samples + 1)

    if start >= end:
        raise ValueError("Invalid direct-path search window")

    return int(np.argmax(np.abs(rir[start:end]))) + start


def drr_db(
    rir: FloatArray,
    sr: int,
    distance: float,
    half_window_ms: float = 1.25,
) -> float:
    """Compute DRR using a 2.5 ms total window around the direct arrival."""
    direct_idx = direct_index(rir, distance, sr)

    half_window_samples = round(sr * half_window_ms / 1000)

    direct_start = max(0, direct_idx - half_window_samples)
    direct_end = min(len(rir), direct_idx + half_window_samples + 1)

    direct_energy = float(np.sum(rir[direct_start:direct_end] ** 2))
    total_energy = float(np.sum(rir**2))
    reverberant_energy = max(total_energy - direct_energy, 0.0)

    return 10 * np.log10((direct_energy + EPS) / (reverberant_energy + EPS))


def trim_rir(
    rir: FloatArray,
    distance: float,
    sr: int,
    pre_ms: float = 1.0,
) -> FloatArray:
    direct_idx = direct_index(rir, distance, sr)
    lead_samples = round(sr * pre_ms / 1000)

    start = max(0, direct_idx - lead_samples)
    return rir[start:]


def convolve(
    audio: FloatArray,
    rir: FloatArray,
    distance: float,
    sr: int,
) -> FloatArray:
    rir = trim_rir(rir, distance, sr)
    return fftconvolve(audio, rir, mode="full")


def loop_to_length(
    audio: FloatArray,
    target_length: int,
    offset_ms: float,
    sr: int,
) -> FloatArray:
    offset = round(offset_ms * sr / 1000)

    if len(audio) == 0:
        raise ValueError("Cannot loop empty audio")

    repeats = int(np.ceil((offset + target_length) / len(audio)))
    return np.tile(audio, repeats)[offset : offset + target_length]


def rms(audio: FloatArray) -> float:
    return np.sqrt(np.mean(audio**2))


def normalize_rms(audio: FloatArray) -> FloatArray:
    return audio / (rms(audio) + EPS)


def active_speech_mask(
    speech: FloatArray,
    sr: int = 16000,
    frame_ms: float = 25,
    threshold: float = 0.01,
) -> BoolArray:
    frame_len = int(sr * frame_ms / 1000)

    mask = np.zeros(len(speech), dtype=bool)
    energies = []

    starts = list(range(0, len(speech), frame_len))

    for start in starts:
        frame = speech[start : start + frame_len]
        energies.append(np.mean(frame**2))

    peak = max(energies) + EPS
    cutoff = threshold * peak

    for start, energy in zip(starts, energies):
        if energy >= cutoff:
            mask[start : start + frame_len] = True

    return mask


def signal_power(signal: FloatArray, mask: BoolArray) -> float:
    """Return mean-square power over masked samples."""
    if not np.any(mask):
        raise ValueError("Activity mask selects no samples")

    return float(np.mean(signal[mask] ** 2))


def measure_snr_db(
    speech: FloatArray,
    noise: FloatArray,
    mask: BoolArray,
) -> float:
    p_speech = signal_power(speech, mask)
    p_noise = signal_power(noise, mask) + EPS

    return 10 * np.log10(p_speech / p_noise)


def noise_gain_for_snr(
    speech: FloatArray,
    noise: FloatArray,
    target_snr_db: float,
    mask: BoolArray,
) -> float:
    snr_diff_db = measure_snr_db(speech, noise, mask) - target_snr_db

    # snr_diff_db = 20 * log10(g)
    return 10 ** (snr_diff_db / 20)


def pink_noise(n: int, rng: np.random.Generator) -> FloatArray:
    X = rng.standard_normal(n // 2 + 1) + 1j * rng.standard_normal(n // 2 + 1)
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    X /= np.sqrt(f)
    X[0] = 0.0
    x = np.fft.irfft(X, n=n)
    return x / (x.std() + 1e-12)


def prevent_clipping(
    mixture: FloatArray,
    speech: FloatArray,
    noise: FloatArray,
    max_peak: float = 0.99,
) -> tuple[FloatArray, FloatArray, FloatArray, float, np.bool_]:
    peak = np.max(np.abs(mixture))
    scale: float = 1.0

    over = peak > max_peak
    if over:
        scale = max_peak / peak
        mixture *= scale
        speech *= scale
        noise *= scale

    return mixture, speech, noise, scale, over

def clip(audio: FloatArray, clipped_fraction: float) -> FloatArray:
    peak = float(np.max(np.abs(audio)))
    threshold = float(np.quantile(np.abs(audio), 1.0 - clipped_fraction))
    if threshold <= 0.0:
        return audio
    return np.clip(audio, -threshold, threshold) * (peak / threshold)


def band_limit(audio: FloatArray, sr: int, target_sr: int = 8000) -> FloatArray:
    """Remove everything above target_sr / 2 by resampling down and back up.

    Gives the brick-wall cutoff URGENT2024 shows (50-75 dB down above ~4 kHz); target_sr
    7000 gives the ~3.5 kHz variant. Output length matches the input.
    """
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr, target_sr)
    up, down = target_sr // g, sr // g
    restored = resample_poly(resample_poly(audio, up, down), down, up)
    return restored[: len(audio)].astype(audio.dtype, copy=False)
