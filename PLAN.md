# mic-denoiser: plan and contracts

A personal real-time microphone noise suppressor: a tiny causal neural network trained on this machine's GPU, specialised on the noise of the owner's room, running on the CPU with a small footprint.

## Why not "train on silence only"

A network that only ever hears room noise has no example of what must be kept, so it cannot learn to separate voice from noise.
The working recipe is supervised: mix clean speech with noise on the fly, feed the mixture, and train the network to return the clean speech.
The owner's room-noise recordings are the key ingredient: they are oversampled as the noise source, so the model specialises on that room and that microphone, while public noise sets keep it robust to noises that were not recorded.

## Targets

- Audio: 48 kHz mono, causal, total algorithmic latency at most 20 ms (one hop plus the window overlap, Contract 1), no lookahead frames.
  The model in `artifacts/` uses an overlap of 240 samples: 15 ms.
- CPU: at most 0.5 ms of single-thread inference per 10 ms frame on a Ryzen 5 5500 (real-time factor 0.05), measured in the runtime, STFT included.
- RAM: runtime process at most 60 MB resident.
- Model size: at most 500k parameters.
- Quality: clearly better SI-SDR and STOI than the noisy input on the held-out validation set, including held-out room noise, with no audible speech damage at high SNR.

## Layout and ownership

| Path | Owner | Content |
| --- | --- | --- |
| `src/denoiser/data/`, `scripts/data/`, `data/` | data agent | downloads, room-noise recorder, on-the-fly mixing dataset |
| `src/denoiser/dsp.py`, `src/denoiser/model/`, `src/denoiser/train.py`, `src/denoiser/evaluate.py`, `src/denoiser/export.py`, `configs/` | model agent | STFT, network, training, evaluation, ONNX export, test vectors |
| `runtime/` | runtime agent | Rust real-time app |
| `PLAN.md`, `pyproject.toml`, `README.md` | planner | contracts, environment |

An agent edits only the paths it owns.
A needed change to a contract in this file is reported to the planner, not made unilaterally.
Extra Python packages are added with `uv add <pkg>` from the repo root (retry once if another `uv` process holds the lock).
All downloads, caches and build output stay on drive `E:` inside this repo (`data/`, `.uv-cache/`, `runtime/target/`); drive `C:` has only 25 GB free.
Nobody commits; the planner handles git.

## Contract 1: STFT (shared by Python and Rust)

- Sample rate 48000 Hz, frame length `N = 960`, hop `H = 480`, 481 bins.
- Overlap `L`, 1 to 480: the number of samples two output frames share, read from the `overlap` field of `model.json` (480 when the field or the file is absent).
- Analysis window, `n = 0..N-1`: `a[n] = sin(pi/2 * (n + 0.5) / (N-L))` for `n < N-L`, then `a[n] = cos(pi/2 * (n - (N-L) + 0.5) / L)`.
- Product window `p`, non-zero only on the last `H + L` samples of the frame: a `sin^2` rise over `L` samples, 1 for `H - L` samples, a `cos^2` fall over `L` samples. Copies one hop apart sum to 1.
- Synthesis window: `s[n] = p[n] / a[n]` on that support, 0 elsewhere. `L = 480` makes both windows the symmetric sine window `sin(pi * (n + 0.5) / N)`.
- Analysis of frame `t`: samples `x[t*H : t*H + N] * a`, unnormalised real FFT (numpy `rfft` convention). The stream is primed with `N - H` zeros, so frame `t` ends at input sample `(t+1)*H`.
- Synthesis: inverse real FFT with `1/N` scaling, times `s`, overlap-add with hop `H`. Each call emits `H` samples, the frame's samples `N-H-L` to `N-L`.
- The chain analysis then synthesis is an identity delayed by `L` samples.

## Contract 2: streaming ONNX model

One call per frame, all tensors float32, batch fixed to 1.

| Name | Direction | Shape | Meaning |
| --- | --- | --- | --- |
| `spec` | input | `[1, 481, 2]` | noisy frame spectrum, real and imaginary |
| `state` | input | `[1, S]` | every recurrent and convolutional state, flattened into one vector; zeros at stream start |
| `enh` | output | `[1, 481, 2]` | enhanced frame spectrum |
| `state_out` | output | `[1, S]` | state to feed into the next call |

`S` is static and read from the model's input shape.
Feature extraction (band energies, normalisation, compression) lives inside the ONNX graph, so the runtime only does STFT, inference and inverse STFT.
The exported file is `artifacts/model.onnx`, opset chosen by the model agent and stated in `artifacts/model.json` together with `S`, parameter count, sample rate and the window `overlap` the model was trained with.
`model.json` stays next to the model under the same base name: with the wrong overlap the model sees spectra it was not trained on.

## Contract 3: golden test vectors

`artifacts/testvec/noisy.wav` (48 kHz mono, about 10 s) and `artifacts/testvec/enhanced_ref.wav`, the latter produced by the Python streaming reference: Contract 1 STFT in numpy plus `onnxruntime` on `artifacts/model.onnx`.
The Rust runtime's offline mode must reproduce `enhanced_ref.wav` with a maximum absolute sample error of at most `1e-3`.
Until the real model exists, the runtime agent generates its own identity model with the Contract 2 signature (`enh = spec`, `S = 1`).

## Contract 4: data API

```python
from denoiser.data import build_dataloader

loader = build_dataloader(split="train", batch_size=32, segment_seconds=3.0, num_workers=6, seed=0)
batch = next(iter(loader))
batch["noisy"]  # float32 [B, T], 48 kHz, T = segment_seconds * 48000
batch["clean"]  # float32 [B, T], the target, time-aligned with noisy
```

`split` is `"train"` (infinite, random mixes) or `"val"` (finite, deterministic, identical on every run).
Validation uses speakers, noise files and room-noise segments never seen in training.
Room noise lives in `data/room_noise/*.wav`; when the folder is empty the loader works with public noise only, and it picks up new recordings without code changes.
A third split, `"val_impact"`, is a fixed set of held-out speech with held-out impact sounds (typing, clicks, claps, knocks) on top and no other noise.
A fourth split, `"val_pause"`, is a fixed set where the speech pauses over a steady noise bed while impacts go on inside the pause.
A fifth split, `"val_own"`, exists once the owner has recorded their voice (`scripts/data/own_voice.py`): their held-out voice under room noise with room impacts on the syllables; `own_voice_share` mixes that voice into the training speech.
Two optional arguments, off by default, add an impact layer over speech in training mixtures and pin the room files used for validation; `configs/impact.yaml` sets both.

## Phases

1. Scaffold and contracts (planner, done).
2. Parallel build: data agent, model agent, runtime agent.
3. Integration: smoke training on real data, export, Rust parity test (planner).
4. Owner records 15 to 30 minutes of room noise with `uv run python -m denoiser.data.record_noise`.
5. Full training on the RTX 3060, evaluation, export.
6. Real-time test: microphone into the runtime, output to the Voicemeeter virtual input, measure CPU and RAM.
