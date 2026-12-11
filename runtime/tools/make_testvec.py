"""Write Contract 3 golden vectors for any Contract 2 model, next to the model.

uv run python runtime/tools/make_testvec.py <folder with model.onnx>
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from denoiser.dsp import SAMPLE_RATE as RATE
from denoiser.dsp import stream_wave
from denoiser.model.streaming import OnnxStep, exported_overlap


def noisy_signal(seconds=10):
    rng = np.random.default_rng(0)
    t = np.arange(seconds * RATE) / RATE
    syllables = np.clip(np.sin(2 * np.pi * 3 * t), 0, None)
    voice = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 20))
    return (0.15 * syllables * voice + 0.03 * rng.standard_normal(t.size)).astype(np.float32)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    model = folder / "model.onnx"
    noisy = noisy_signal()
    enhanced = stream_wave(noisy, OnnxStep(model), exported_overlap(model))
    vectors = folder / "testvec"
    vectors.mkdir(exist_ok=True)
    sf.write(vectors / "noisy.wav", noisy, RATE, subtype="FLOAT")
    sf.write(vectors / "enhanced_ref.wav", enhanced, RATE, subtype="FLOAT")
    print(f"wrote {vectors}")
