# denoise-rt

Removes background noise from a microphone in real time and plays the clean voice into a virtual audio device, so any app can use it as its microphone.

## Build

```powershell
cd runtime
cargo build --release    # target\release\denoise-rt.exe
```

A full release build takes about five minutes: link-time optimisation covers every dependency.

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

`process` reads 48 kHz mono and its output lags the input by the window overlap, the `overlap` field of the `model.json` next to the model: 480 samples when there is none.
Copy a model together with that file.

## Status line

`run` prints one line every five seconds.
The frame count, average and worst time per frame (STFT, model, inverse STFT) and latency cover that interval; the other fields count from the start.

- `latency`: microphone to output, computed from the devices' timestamps; it includes the model's 15 ms: a 10 ms hop plus the window overlap of the model in `artifacts`, 240 samples.
  An older model without an `overlap` field takes 20 ms.
  It varies by several milliseconds between launches, and part of that is not real: the Voicemeeter driver's clock can start with an error of up to 6.5 ms, so compare medians of many launches.
  It also depends on when the first program opened the microphone, which sets how late Windows hands out its audio.
  It ends where the output device's clock says a sample plays: what Voicemeeter and the app that records from it add comes on top, and so does any delay inside the microphone that its driver does not report.
- `underruns`: times the output ran dry and played silence.
- `overruns`: samples lost because a buffer was full.
- `device xruns`: gaps reported by the capture device.
  One at start-up is normal.
- `drift`: samples added and removed by stretching to follow the two devices' clocks.
- `discarded`: samples cut at once, to drop what start-up queued or to recover from a long stall.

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
`src/realtime/wasapi.rs` opens both devices in WASAPI shared mode, each at the shortest period it offers, or at Windows' default 10 ms when it refuses; `run` prints the periods it got.
The output stream is raw, which skips the device's own effects and shortens Voicemeeter's period from 2.7 to 2 ms; a device that refuses raw streams gets a normal one.
The model processes a few frames of silence before the devices open, so a slow first frame queues no audio.
The output device buffer is kept at two of its periods, so a refill may come a whole period late; with one, raw streams lose audio.
Devices at other rates or channel counts are converted on the processing thread (input, output resampling) and in the callbacks (channels).
`src/realtime/playback.rs` explains how the playback buffer is kept at one hop plus 1 ms; each underrun raises that reserve by 1 ms, up to 6 ms.

Inference uses `tract-onnx`: on a 308k-parameter stand-in it was faster and smaller in memory than ONNX Runtime through `ort`.
`src/accel/` replaces the operators that dominate the model's run time with AVX2 code that works on the tensors where they lie: matrix products, convolutions, softmax, GRU gates, sums, layout changes, slices, concatenations and products with a broadcast operand.
Operators it does not cover, and CPUs without AVX2 and FMA, stay with tract; the outputs agree within the golden test's tolerance either way.
Convolutions with three taps at a stride of one (`up_half`, `up_full`, `refine`) use Winograd's F(2,3) in `src/accel/winograd.rs`: four products over the channels give two neighbouring outputs where the direct form takes six, with the kernels transformed once at load.
It took the pinned `bench` median from 139.7 to 135.7 µs per frame on a Ryzen 5 5500.
The stride-2 `encoder_quarter` gains nothing from it: only its even outputs are needed, which take three products, as many as the direct form; `encoder_half` has five taps.

tract allocates every intermediate tensor.
`src/recycle.rs` is a global allocator that hands the processing thread its own freed blocks back, so that thread does not enter the heap after the first frame.

The second logical processor of a core runs a frame about 6% slower than the first on a Ryzen 5 5500, so `bench` gives one of two medians unless it is pinned to one processor.
