This repository contains tools used to develop the tiro asr models submitted for evaluation on the FFASR benchmark. The submitted model is [rohansheth/tiro-qwen3-asr-1.7b-v2](https://huggingface.co/rohansheth/tiro-qwen3-asr-1.7b-v2), a far-field fine-tune of [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf), currently **#1 on the [FFASR leaderboard](https://huggingface.co/spaces/treble-technologies/ffasr)**.

## Results

WER, lower is better. Full breakdown on the [model card](https://huggingface.co/rohansheth/tiro-qwen3-asr-1.7b-v2).

| Benchmark | Base | Tiro |
|---|---:|---:|
| [FFASR](https://huggingface.co/spaces/treble-technologies/ffasr) average | 13.41 | **12.01** |
| FFASR low SNR | 29.26 | **26.02** |
| [NOIZEUS](https://ecs.utdallas.edu/loizou/speech/noizeus/) (0–15 dB) | 9.23 | **7.85** |
| [CHiME-4](https://www.chimechallenge.org/challenges/chime4/) real | 4.71 | **4.19** |
| [VITW-Bench](https://github.com/xzf-thu/Voices-in-the-Wild-Bench) | 7.09 | **6.40** |
| [VOiCES](https://iqtlabs.github.io/voices/) | 8.88 | **8.30** |
| [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) (8 public splits) | 4.311 | 4.310 |

## Contents

- `audio_utils/` — DSP primitives and the scene renderer that mixes reverberant speech with spatialised noise.
- `data_utils/` — dataset indexing, recipe sampling, room folds, the PyTorch `SceneDataset` and the Qwen3-ASR collator.
- `training_utils/` — distillation trainer and training callbacks (per-band WER, scene epochs).
- `eval_utils/` — transcription and text normalisation used for WER.
- `scripts/` — data ingestion, eval-set preparation, benchmark evaluations and probes.
- `configs/` — training config (`train.toml`).
- `ffasr_submission/` — the custom evaluator and requirements submitted to the FFASR leaderboard.
- `tests/` — pytest suite.
- `train.py` — training entry point.

## Running

```bash
uv sync                                          # install
uv run python train.py --config configs/train.toml --fold 1   # train
uv run ffasr-evaluate-snr --help                 # per-SNR-band WER evaluation
uv run python -m scripts.<name> --help           # any other script
uv run --extra test pytest                       # tests
```
