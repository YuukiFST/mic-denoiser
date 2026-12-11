"""Write Contract 3 golden vectors for any Contract 2 model, next to the model.

uv run python runtime/tools/make_testvec.py <folder with model.onnx>
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

RATE, N, H = 48000, 960, 480


def noisy_signal(seconds=10):
    rng = np.random.default_rng(0)
    t = np.arange(seconds * RATE) / RATE
    syllables = np.clip(np.sin(2 * np.pi * 3 * t), 0, None)
    voice = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 20))
    return (0.15 * syllables * voice + 0.03 * rng.standard_normal(t.size)).astype(np.float32)


def stream(session, x):
    window = np.sin(np.pi * (np.arange(N) + 0.5) / N)
    state = np.zeros(session.get_inputs()[1].shape, np.float32)
    x = np.concatenate([np.zeros(N - H, np.float32), x])
    overlap = np.zeros(N - H)
    out = []
    for start in range(0, len(x) - N + 1, H):
        spectrum = np.fft.rfft(x[start : start + N] * window)
        spec = np.stack([spectrum.real, spectrum.imag], -1)[None].astype(np.float32)
        enh, state = session.run(["enh", "state_out"], {"spec": spec, "state": state})
        frame = np.fft.irfft(enh[0, :, 0] + 1j * enh[0, :, 1], N) * window
        out.append(overlap + frame[:H])
        overlap = frame[H:]
    return np.concatenate(out).astype(np.float32)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    session = ort.InferenceSession(folder / "model.onnx", providers=["CPUExecutionProvider"])
    noisy = noisy_signal()
    vectors = folder / "testvec"
    vectors.mkdir(exist_ok=True)
    sf.write(vectors / "noisy.wav", noisy, RATE, subtype="FLOAT")
    sf.write(vectors / "enhanced_ref.wav", stream(session, noisy), RATE, subtype="FLOAT")
    print(f"wrote {vectors}")
