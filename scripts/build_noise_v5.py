"""Build the extra v5 noise pools: DNS5 fullband noise, MUSAN music, and MUSAN babble.

Every row is 16 kHz mono FLAC with columns audio{bytes,path}, source, category and
duration_s, so the training loader reads it like bilguun/musan-noise. Archives are
streamed (download -> decompress -> resample -> parquet), so the 48 kHz originals never
land on disk; a shard is published only when complete, so a dropped stream is rerun.

  dns5   one DNS5 noise_fullband tar.bz2 (Azure)            -> source "dns5"
  musan  MUSAN from the corypaik/musan parquet mirror: instrumental music -> "musan_music"
         (vocal tracks dropped via MUSAN's ANNOTATIONS), speech -> chunks for babble
  babble sum 3-7 MUSAN speech chunks from different files    -> source "babble"
  finalize  label DNS5's AudioSet clips (bare YouTube ids) from the AudioSet segment CSVs;
            --drop-speech removes clips that may carry words (SPEECH_LABELS for AudioSet,
            SPEECHLIKE_NAME for Freesound names, and unlabelled AudioSet ids)

MUSAN's noise section is not rebuilt: training keeps reading bilguun/musan-noise for it,
so the validation scenes stay identical to v4's.
"""

from __future__ import annotations

import argparse
import io
import re
import subprocess
import tarfile
from collections.abc import Iterator, Sequence
from math import gcd
from pathlib import Path
from typing import IO, Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

from scripts.noise_eval_io import write_parquet

SR = 16_000
DNS5_URL = (
    "https://dnschallengepublic.blob.core.windows.net/dns5archive/V5_training_dataset/"
    "noise_fullband/datasets_fullband.noise_fullband.{name}.tar.bz2"
)
DNS5_ARCHIVES = tuple(f"audioset_{i:03d}" for i in range(7)) + ("freesound_000", "freesound_001")
MUSAN_REPO = "corypaik/musan"  # all of MUSAN at 16 kHz; one row group per shard
# The parquet mirror omits MUSAN's ANNOTATIONS; this mirror keeps them (tiny text files).
MUSAN_ANNOTATIONS_REPO = "FluidInference/musan"
MUSAN_MUSIC_COLLECTIONS = ("fma", "fma-western-art", "hd-classical", "jamendo", "rfm")
MIN_SECONDS = 1.0
SPEECH_CHUNK_SECONDS = 30.0


def flac_bytes(audio: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, SR, format="FLAC", subtype="PCM_16")
    return buffer.getvalue()


def to_16k_mono(raw: bytes) -> np.ndarray | None:
    """Decode, downmix, resample to 16 kHz; None for clips too short or digitally silent."""
    audio, rate = sf.read(io.BytesIO(raw), dtype="float64", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SR:
        g = gcd(rate, SR)
        audio = resample_poly(audio, SR // g, rate // g)
    if audio.size < MIN_SECONDS * SR or np.sqrt(np.mean(audio**2)) < 1e-5:
        return None
    peak = np.max(np.abs(audio))
    if peak > 0.99:  # resampling can overshoot full scale; keep PCM_16 from wrapping
        audio *= 0.99 / peak
    return audio


def stream(url_or_path: str, decompress: Sequence[str]) -> tuple[IO[bytes], list[subprocess.Popen]]:
    """Download (or cat) and decompress in child processes; return the decompressed pipe."""
    if url_or_path.startswith("http"):
        fetch = ["curl", "-sSfL", "--retry", "3", url_or_path]
    else:
        fetch = ["cat", url_or_path]
    first = subprocess.Popen(fetch, stdout=subprocess.PIPE)
    second = subprocess.Popen(list(decompress), stdin=first.stdout, stdout=subprocess.PIPE)
    assert first.stdout is not None and second.stdout is not None
    first.stdout.close()
    return second.stdout, [first, second]


def tar_wavs(pipe: IO[bytes], limit: int) -> Iterator[tuple[str, bytes]]:
    seen = 0
    with tarfile.open(fileobj=pipe, mode="r|") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".wav"):
                continue
            handle = archive.extractfile(member)
            assert handle is not None
            yield member.name, handle.read()
            seen += 1
            if limit and seen >= limit:
                return


def finish(processes: list[subprocess.Popen], truncated: bool) -> None:
    for process in processes:
        if truncated:
            process.kill()
        code = process.wait()
        if code not in (0, None) and not truncated:
            raise RuntimeError(f"{process.args[0]} exited with {code}")


def dns5_category(name: str) -> str:
    # Freesound files carry their class ("door_Freesound_validated_...");
    # AudioSet files are bare YouTube ids, so their class is unknown here.
    stem = Path(name).stem
    match = re.match(r"(.+?)_Freesound", stem)
    return match.group(1) if match else "audioset"


def build_dns5(args: argparse.Namespace) -> None:
    source = args.input or DNS5_URL.format(name=args.archive)
    pipe, processes = stream(source, ["bzip2", "-dc"])

    def rows() -> Iterator[dict[str, Any]]:
        for name, raw in tar_wavs(pipe, args.limit):
            audio = to_16k_mono(raw)
            if audio is None:
                continue
            yield {
                "audio": {"bytes": flac_bytes(audio), "path": f"dns5/{Path(name).name[:-4]}.flac"},
                "source": "dns5",
                "category": dns5_category(name),
                "duration_s": audio.size / SR,
            }

    count = write_parquet(args.output, rows())
    finish(processes, truncated=bool(args.limit))
    print(f"DNS5_OK {args.archive} rows={count} -> {args.output}", flush=True)


def musan_vocal_tracks() -> set[str]:
    """Track ids MUSAN annotates as having vocals (column 3 == "Y"); singing carries words."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    vocal: set[str] = set()
    for collection in MUSAN_MUSIC_COLLECTIONS:
        text = fs.read_text(f"datasets/{MUSAN_ANNOTATIONS_REPO}/music/{collection}/ANNOTATIONS")
        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[2] == "Y":
                vocal.add(parts[0])
    if not vocal:
        raise RuntimeError("No vocal annotations found; refusing to build an unfiltered music pool")
    return vocal


def musan_rows(section: str, limit: int) -> Iterator[tuple[str, np.ndarray]]:
    """(path, 16 kHz audio) for each MUSAN file in one section, read shard by shard."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    seen = 0
    for shard in sorted(fs.glob(f"datasets/{MUSAN_REPO}/{section}/*.parquet")):
        with fs.open(shard, "rb", block_size=2**26) as handle:
            table = pq.read_table(handle, columns=["audio", "path"])
        for audio, path in zip(table.column("audio").to_pylist(), table.column("path").to_pylist()):
            decoded = to_16k_mono(audio["bytes"])
            if decoded is not None:
                yield path, decoded
                seen += 1
                if limit and seen >= limit:
                    return
        del table


def build_musan(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vocal = musan_vocal_tracks()
    dropped = 0

    def music() -> Iterator[dict[str, Any]]:
        nonlocal dropped
        for path, audio in musan_rows("music", args.limit):
            stem = Path(path).stem
            if stem in vocal:
                dropped += 1
                continue
            yield {
                "audio": {"bytes": flac_bytes(audio), "path": f"musan_music/{stem}.flac"},
                "source": "musan_music",
                "category": Path(path).parent.name,
                "duration_s": audio.size / SR,
            }

    def speech() -> Iterator[dict[str, Any]]:
        # Fixed chunks keep babble building cheap: decode only the pieces it uses.
        chunk = int(SPEECH_CHUNK_SECONDS * SR)
        for path, audio in musan_rows("speech", args.limit):
            stem = Path(path).stem
            for k, start in enumerate(range(0, audio.size - SR * 5, chunk)):
                piece = audio[start : start + chunk]
                yield {
                    "audio": {"bytes": flac_bytes(piece), "path": f"musan_speech/{stem}_{k:03d}.flac"},
                    "file": stem,
                    "category": Path(path).parent.name,
                    "duration_s": piece.size / SR,
                }

    music_rows = write_parquet(args.output_dir / "musan_music.parquet", music())
    speech_rows = write_parquet(args.output_dir / "musan_speech_chunks.parquet", speech())
    print(f"MUSAN_OK music={music_rows} (vocal tracks dropped={dropped}) "
          f"speech_chunks={speech_rows}", flush=True)


def active_rms(audio: np.ndarray) -> float:
    frames = audio[: audio.size // 320 * 320].reshape(-1, 320)  # 20 ms
    energy = np.mean(frames**2, axis=1)
    active = energy[energy > energy.max() * 1e-4]  # within 40 dB of the loudest frame
    return float(np.sqrt(active.mean())) if active.size else 0.0


def build_babble(args: argparse.Namespace) -> None:
    table = pq.read_table(args.speech, columns=["audio", "file"])
    files = np.asarray(table.column("file").to_pylist())
    audio_column = table.column("audio")
    by_file: dict[str, list[int]] = {}
    for index, name in enumerate(files):
        by_file.setdefault(str(name), []).append(index)
    names = sorted(by_file)
    rng = np.random.default_rng(args.seed)
    length = int(args.seconds * SR)

    def rows() -> Iterator[dict[str, Any]]:
        for clip in range(args.count):
            talkers = int(rng.integers(3, 8))
            mix = np.zeros(length)
            for name in rng.choice(names, size=talkers, replace=False):
                row = int(rng.choice(by_file[str(name)]))
                voice, _ = sf.read(io.BytesIO(audio_column[row].as_py()["bytes"]), dtype="float64")
                if voice.size < length:
                    voice = np.tile(voice, int(np.ceil(length / voice.size)))
                start = int(rng.integers(0, voice.size - length + 1))
                voice = voice[start : start + length]
                level = active_rms(voice)
                if level <= 0.0:
                    continue
                # Equal loudness +-3 dB, so no single talker stands out as intelligible.
                mix += voice / level * 10 ** (rng.uniform(-3.0, 3.0) / 20)
            mix *= 0.1 / max(float(np.sqrt(np.mean(mix**2))), 1e-9)
            peak = np.max(np.abs(mix))
            if peak > 0.99:
                mix *= 0.99 / peak
            yield {
                "audio": {"bytes": flac_bytes(mix), "path": f"babble/babble_{clip:05d}.flac"},
                "source": "babble",
                "category": f"talkers_{talkers}",
                "duration_s": length / SR,
            }

    count = write_parquet(args.output, rows())
    print(f"BABBLE_OK rows={count} -> {args.output}", flush=True)


# AudioSet classes that can carry words (from a keyword + ontology sweep of all 527
# classes). A noise clip with any of these could put a second, possibly intelligible
# talker in the scene, which the dry teacher never hears, so the student would be taught
# to drop real words. Non-lexical voice sounds (laughter, crying, screaming, humming,
# sighs, groans, cheering, applause) are kept: they are realistic noise with no words.
SPEECH_LABELS = frozenset({
    # Human voice > Speech subtree
    "Speech", "Male speech, man speaking", "Female speech, woman speaking",
    "Child speech, kid speaking", "Conversation", "Narration, monologue", "Babbling",
    "Speech synthesizer",
    # Shouting with words, and whispering
    "Shout", "Yell", "Battle cry", "Children shouting", "Whispering",
    # Human voice > Singing subtree, plus vocal music classes under Music
    "Singing", "Choir", "Yodeling", "Chant", "Mantra", "Male singing", "Female singing",
    "Child singing", "Synthetic singing", "Rapping", "Vocal music", "A capella",
    # Group sounds that are mostly people talking
    "Chatter", "Crowd", "Hubbub, speech noise, speech babble", "Children playing",
    # Broadcast sources, almost always speech
    "Radio", "Television",
})
# Freesound clips carry their class in the file name ("typing_Freesound_..."); screen
# those names with the same vocabulary.
SPEECHLIKE_NAME = re.compile(
    r"speech|speak|talk|conversation|narrat|voice|vocal|whisper|shout|yell|babbl|chatter|"
    r"crowd|hubbub|sing(?!ing[ _-]?bowl)|choir|chant|(?<![a-z])rap(?![a-z])|rapping|radio|"
    r"television|(?<![a-z])tv(?![a-z])|announce",
    re.IGNORECASE,
)


def audioset_labels(csv_dir: Path) -> dict[str, list[str]]:
    import csv

    names: dict[str, str] = {}
    with open(csv_dir / "class_labels_indices.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            names[row["mid"]] = row["display_name"]
    labels: dict[str, list[str]] = {}
    for split in ("balanced_train_segments", "eval_segments", "unbalanced_train_segments"):
        with open(csv_dir / f"{split}.csv") as handle:
            for line in handle:
                if line.startswith("#"):
                    continue
                ytid, _, _, mids = line.rstrip("\n").split(", ", 3)
                labels[ytid] = [names.get(m, m) for m in mids.strip('"').split(",")]
    return labels


def build_finalize(args: argparse.Namespace) -> None:
    import json

    import pyarrow as pa

    labels = audioset_labels(args.audioset_csv_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"dropped_speech": 0, "dropped_unlabelled": 0, "rows": {}}
    for shard in sorted(args.input_dir.glob("*.parquet")):
        if shard.name == "musan_speech_chunks.parquet":
            continue  # babble ingredients, not a noise pool
        table = pq.read_table(shard)
        if shard.name.startswith("dns5_"):
            categories, keep = [], []
            paths = table.column("audio").combine_chunks().field("path").to_pylist()
            for path, category in zip(paths, table.column("category").to_pylist(), strict=True):
                if category == "audioset":
                    found = labels.get(Path(path).stem)
                    if found is None:
                        # No labels means no way to rule out speech; with --drop-speech, drop.
                        report["dropped_unlabelled"] += args.drop_speech
                        keep.append(not args.drop_speech)
                        categories.append("unknown")
                        continue
                    speechy = bool(SPEECH_LABELS.intersection(found))
                    category = "; ".join(found)
                else:
                    speechy = bool(SPEECHLIKE_NAME.search(category))
                report["dropped_speech"] += speechy and args.drop_speech
                keep.append(not (speechy and args.drop_speech))
                categories.append(category)
            table = table.set_column(table.schema.get_field_index("category"), "category",
                                     pa.array(categories, pa.string()))
            table = table.filter(pa.array(keep))
        out = args.output_dir / shard.name
        pq.write_table(table, out, row_group_size=64)
        report["rows"][shard.name] = table.num_rows
    (args.output_dir / "finalize_report.json").write_text(json.dumps(report, indent=2))
    print("FINALIZE_OK", json.dumps(report), flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    dns5 = sub.add_parser("dns5")
    dns5.add_argument("--archive", choices=DNS5_ARCHIVES, required=True)
    dns5.add_argument("--output", type=Path, required=True)
    dns5.add_argument("--input", help="Local copy instead of the Azure URL.")
    dns5.add_argument("--limit", type=int, default=0, help="Stop after N wavs (smoke tests).")
    musan = sub.add_parser("musan")
    musan.add_argument("--output-dir", type=Path, required=True)
    musan.add_argument("--limit", type=int, default=0, help="Files per section (smoke tests).")
    babble = sub.add_parser("babble")
    babble.add_argument("--speech", type=Path, required=True)
    babble.add_argument("--output", type=Path, required=True)
    babble.add_argument("--count", type=int, default=2000)
    babble.add_argument("--seconds", type=float, default=20.0)
    babble.add_argument("--seed", type=int, default=0)
    finalize = sub.add_parser("finalize")
    finalize.add_argument("--input-dir", type=Path, required=True)
    finalize.add_argument("--output-dir", type=Path, required=True)
    finalize.add_argument("--audioset-csv-dir", type=Path, required=True)
    finalize.add_argument("--drop-speech", action="store_true")
    args = parser.parse_args(argv)
    {"dns5": build_dns5, "musan": build_musan, "babble": build_babble,
     "finalize": build_finalize}[args.command](args)


if __name__ == "__main__":
    main()
