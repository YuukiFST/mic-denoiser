"""Turn the owner's voice recordings into clean speech for training.

    uv run python scripts/data/own_voice.py [--model artifacts/model.onnx]

Reads data/own_voice/*.wav (recorded in a quiet room, no typing) and writes
data/own_voice/clean/*.wav: each recording through the shipped model, which removes the room's
floor from the pauses, as mono 16-bit like the prepared speech. `data.own_voice_share` in a
training config then mixes this voice in as speech. The audio stays on this machine.
"""

import argparse
from pathlib import Path

import soundfile

from denoiser.data.streams import DATA_DIR, OWN_VOICE_DIR, SAMPLE_RATE
from denoiser.evaluate import enhance_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.onnx"))
    arguments = parser.parse_args()
    target = DATA_DIR / OWN_VOICE_DIR
    target.mkdir(parents=True, exist_ok=True)
    for source in sorted(target.parent.glob("*.wav")):
        enhance_file(arguments.model, source, target / source.name)
        samples, _ = soundfile.read(target / source.name, dtype="float32")
        soundfile.write(target / source.name, samples, SAMPLE_RATE, subtype="PCM_16")
        print(f"{source.name}: {len(samples) / SAMPLE_RATE / 60:.1f} min")


if __name__ == "__main__":
    main()
