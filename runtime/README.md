# denoise-rt

Removes background noise from a microphone in real time and plays the clean voice into a virtual audio device, so any app can use it as its microphone.

## Build

```powershell
cd runtime
cargo build --release    # target\release\denoise-rt.exe
```

To keep crate downloads off drive C:, set `$env:CARGO_HOME = "$PWD\target\cargo-home"` first; builds made with a different `CARGO_HOME` recompile every dependency.

## Use

```powershell
$exe = "target\release\denoise-rt.exe"
& $exe devices
& $exe run --model ..\artifacts\model.onnx
& $exe run --model ..\artifacts\model.onnx --input "USB PnP" --output "Voicemeeter Input" --mix 0.9
& $exe process noisy.wav clean.wav --model ..\artifacts\model.onnx
& $exe bench --model ..\artifacts\model.onnx
```

`--input` and `--output` take a device name or a unique part of it.
The default output is `Voicemeeter Input`; Voicemeeter must be running and route that strip to a virtual output (B1), which other apps then pick as their microphone.
The default input skips VB-Audio devices, since capturing Voicemeeter's own output would feed the program its own sound.
A device missing from `devices` may be disabled in the Windows sound settings.

`--mix` blends the enhanced signal with the original: 0.9 leaves at least a tenth of the original, so noise drops by 20 dB at most.

`process` reads 48 kHz mono and its output lags the input by 480 samples.

## Status line

`run` prints one line every five seconds.
The frame count, average and worst time per frame (STFT, model, inverse STFT) and latency cover that interval; the other fields count from the start.

- `latency`: microphone to output, the model's 20 ms included, computed from the devices' timestamps.
- `underruns`: times the output ran dry and played silence.
- `overruns`: samples lost because a buffer was full.
- `device xruns`: gaps reported by the capture device.
- `drift`: samples added and removed by stretching to follow the two devices' clocks.
- `discarded`: samples cut at once to recover from a long stall.

## Test

```powershell
cargo test
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

The golden-vector test uses `..\artifacts` and says so when it is skipped.
To run it on another model:

```powershell
# from the repo root
uv run python runtime/tools/make_models.py standin runtime/target/standin/model.onnx
uv run python runtime/tools/make_testvec.py runtime/target/standin
$env:DENOISE_RT_ARTIFACTS = "$PWD\runtime\target\standin"
cargo test --manifest-path runtime/Cargo.toml
```

## Design

A capture callback, a processing thread and a playback callback pass mono audio through two lock-free rings; the callbacks never allocate, lock or wait.
Devices at other rates or channel counts are converted on the processing thread (input, output resampling) and in the callbacks (channels).
`src/realtime/playback.rs` explains how the playback buffer is kept at one hop plus 4 ms.

Inference uses `tract-onnx`: on a 308k-parameter stand-in it was faster and smaller in memory than ONNX Runtime through `ort`.
