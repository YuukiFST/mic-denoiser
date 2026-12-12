# mic-denoiser

Removes the background noise of one specific room and microphone from a live microphone signal, on the CPU, with a small neural network trained on that room.

The network is causal, works on 10 ms frames at 48 kHz and has 157k parameters.
A Rust app runs it between the microphone and a virtual audio device, so any program can pick the clean signal as its microphone.

## Use it

Requirements: Windows, Voicemeeter running with `Voicemeeter Input` enabled as a playback device and routed to B1, and a Rust toolchain to build.

```powershell
cd runtime
cargo build --release
target\release\denoise-rt.exe run --model ..\artifacts\model.onnx
```

Then choose `Voicemeeter Out B1` as the microphone in the app that should hear you.
`--mix 0.9` keeps a tenth of the original signal if full suppression sounds unnatural.
Every option is in [runtime/README.md](runtime/README.md).

## Measured on a Ryzen 5 5500

| | Value |
| --- | --- |
| Processing per 10 ms frame, live | 0.15 ms |
| CPU of the live process | about 2% of one core |
| Microphone to output device | 25 to 35 ms, 15 ms of it in the model; it varies with when the microphone was first opened |
| Private memory | 11 MB |
| SI-SDR on 280 held-out mixtures | 16.7 dB to 22.4 dB |
| Impact sounds removed during speech | 9.7 dB |
| STOI on the same mixtures | 0.884 to 0.920 |

Current numbers and their history are in `.perf/baselines.json`; `node .perf/bin/ratchet.mjs measure` followed by `check` re-measures them and fails when one gets worse.

## Train it on your own room

Training needs a CUDA GPU, [uv](https://docs.astral.sh/uv/) and about 90 GB of disk for the public datasets.

```powershell
uv sync
uv run python scripts/data/download.py
uv run python scripts/data/prepare.py
uv run python -m denoiser.data.record_noise --minutes 20     # stay silent, let the room make its usual noise
uv run python -m denoiser.train configs/base.yaml --set data.source=real optimiser.max_steps=100000
uv run python -m denoiser.evaluate runs/base/best.pt --source real --output runs/base/scores.json
uv run python -m denoiser.export runs/base/best.pt --source real
```

The model in `artifacts/` is then fine-tuned for a shorter window overlap, which takes 5 ms off the latency for 0.3 dB of SI-SDR:

```powershell
uv run python -m denoiser.train configs/lowlat.yaml
uv run python -m denoiser.evaluate runs/lowlat240/best.pt --source real --output runs/lowlat240/scores.json
uv run python -m denoiser.export runs/lowlat240/best.pt --source real
```

A further fine-tune teaches it to remove typing, clicks, claps and knocks while you speak.
It mixes short impact sounds from FSD50K and ESC-50 over the speech, plus the transients it finds in recordings of the room made while typing and clicking without speaking:

```powershell
uv run python scripts/data/impact.py                         # once: data/processed/impact_index.json
uv run python -m denoiser.train configs/impact.yaml
uv run python -m denoiser.evaluate runs/impact/best.pt --source real --validation-rooms room_20261210_211327.wav --output runs/impact/scores.json
```

`--validation-rooms` keeps the 280 validation mixtures on the recording they were first scored with, so newer recordings leave the scores comparable; the `impact_over_speech` block scores 128 fixed mixtures of held-out impacts over held-out speech.
The acceptance rule is at the top of `configs/impact.yaml`.

The room recordings are mixed into about half of the training examples, which is what specialises the model; public noise covers what was not recorded.
A recording of silence alone cannot train a denoiser, because the network must also see the speech it has to keep.
100,000 steps take about five hours on an RTX 3060.

Two of the public datasets (EARS and ESC-50) are licensed for non-commercial use, and so is a model trained on them.

## How it is built

[PLAN.md](PLAN.md) holds the contracts between the Python and Rust sides: the STFT, the streaming ONNX signature, the golden test vectors and the data loader API.
