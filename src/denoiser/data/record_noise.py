"""Record the room's own noise for training.

uv run python -m denoiser.data.record_noise --minutes 15 [--device NAME]
"""

import argparse
import queue
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice
import soundfile

from denoiser.data.streams import DATA_DIR, SAMPLE_RATE

DEFAULT_DEVICE = "Microphone (USB PnP Audio Device)"
PREFERRED_HOST_API = "Windows WASAPI"
CLIP_LEVEL = 0.999
METER_FLOOR_DB = -90
METER_WIDTH = 30
METER_SECONDS = 0.1
SILENCE_WARNING_SECONDS = 2.0

INSTRUCTIONS = """
Gravação do ruído do ambiente: {minutes:g} min, dispositivo "{device}".

  - Fique em silêncio: não fale, não cante e não atenda ligações.
  - Deixe o ruído de sempre acontecer: ventoinhas do PC, ar-condicionado, rua.
  - Digite, use o mouse e mexa na cadeira como num dia normal, com pausas.
  - Abra um jogo ou programa pesado por alguns minutos, para as ventoinhas acelerarem.
  - Deixe o microfone na posição e no volume em que você costuma usar.
  - Se alguém falar por perto, pare com Ctrl+C e grave de novo.

Ctrl+C encerra antes da hora e salva o que já foi gravado.
"""


def find_input_device(name: str) -> int:
    """Index of the input device whose name contains `name`, WASAPI first for native 48 kHz."""
    matches = [
        (sounddevice.query_hostapis(device["hostapi"])["name"], index)
        for index, device in enumerate(sounddevice.query_devices())
        if device["max_input_channels"] > 0 and name.lower() in device["name"].lower()
    ]
    if not matches:
        available = sorted(
            {d["name"] for d in sounddevice.query_devices() if d["max_input_channels"] > 0}
        )
        raise SystemExit(
            f'Microfone "{name}" não encontrado. Disponíveis:\n  ' + "\n  ".join(available)
        )
    return min(matches, key=lambda match: match[0] != PREFERRED_HOST_API)[1]


def decibels(value: float) -> float:
    return 20 * np.log10(max(value, 1e-9))


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


class Meter:
    """The live status line, and the running totals for the final summary."""

    def __init__(self, total_seconds: float):
        self.total_seconds = total_seconds
        self.clipped_samples = 0
        self.dropped_blocks = 0
        self.silent_seconds = 0.0
        self.energy = 0.0
        self.frames = 0

    def update(self, block: np.ndarray, overflowed: bool) -> None:
        seconds = len(block) / SAMPLE_RATE
        peak = float(np.abs(block).max())
        clipped = int(np.count_nonzero(np.abs(block) >= CLIP_LEVEL))
        self.clipped_samples += clipped
        self.dropped_blocks += overflowed
        self.silent_seconds = self.silent_seconds + seconds if peak == 0 else 0.0
        self.energy += float(np.square(block, dtype=np.float64).sum())
        self.frames += len(block)

        rms_db = decibels(float(np.sqrt(np.mean(np.square(block)))))
        filled = round(METER_WIDTH * np.clip(1 - rms_db / METER_FLOOR_DB, 0, 1))
        bar = "#" * filled + "-" * (METER_WIDTH - filled)
        warning = ""
        if clipped:
            warning = "  SATURANDO: abaixe o volume do microfone"
        elif self.silent_seconds >= SILENCE_WARNING_SECONDS:
            warning = "  SILÊNCIO DIGITAL: microfone mudo ou desconectado?"
        elif overflowed:
            warning = "  trecho perdido: PC sobrecarregado"
        elapsed = f"{clock(self.seconds)} / {clock(self.total_seconds)}"
        line = f"\r{elapsed}  [{bar}] {max(rms_db, METER_FLOOR_DB):6.1f} dBFS{warning}"
        print(f"{line:<110}", end="", flush=True)

    @property
    def seconds(self) -> float:
        return self.frames / SAMPLE_RATE

    def summary(self) -> str:
        average = decibels(np.sqrt(self.energy / max(self.frames, 1)))
        lines = [f"Duração {clock(self.seconds)}, nível médio {average:.1f} dBFS."]
        if self.energy == 0:
            lines.append("AVISO: só há silêncio digital; confira o microfone e grave de novo.")
        if self.clipped_samples:
            lines.append(
                f"AVISO: {self.clipped_samples} amostras saturadas; se não foram só batidas "
                "isoladas, abaixe o volume do microfone e grave de novo."
            )
        if self.dropped_blocks:
            lines.append(f"AVISO: {self.dropped_blocks} trechos perdidos por sobrecarga do PC.")
        return "\n".join(lines)


def record(device: int, seconds: float, path: Path) -> Meter:
    """Record to `path`; it only gets its final name once complete, so the loader never sees it."""
    blocks: queue.Queue[tuple[np.ndarray, bool]] = queue.Queue()
    meter = Meter(seconds)
    total_frames = round(seconds * SAMPLE_RATE)
    partial = path.with_name(path.name + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)

    def on_audio(data: np.ndarray, _frames, _time, status: sounddevice.CallbackFlags) -> None:
        blocks.put((data[:, 0].copy(), status.input_overflow))

    stream = sounddevice.InputStream(
        samplerate=SAMPLE_RATE,
        blocksize=round(METER_SECONDS * SAMPLE_RATE),
        device=device,
        channels=1,
        dtype="float32",
        callback=on_audio,
    )
    with soundfile.SoundFile(
        partial, "w", samplerate=SAMPLE_RATE, channels=1, format="WAV", subtype="PCM_24"
    ) as file:
        try:
            with stream:
                while meter.frames < total_frames:
                    block, overflowed = blocks.get(timeout=5)
                    block = block[: total_frames - meter.frames]
                    file.write(block)
                    meter.update(block, overflowed)
        except KeyboardInterrupt:
            print("\nInterrompido.")
        except queue.Empty:
            print("\nO microfone parou de enviar áudio.")
    if meter.frames == 0:
        partial.unlink()
        raise SystemExit("Nada foi gravado.")
    partial.replace(path)
    return meter


def main() -> None:
    for output in (sys.stdout, sys.stderr):
        output.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Grava o ruído do ambiente para o treino.")
    parser.add_argument("--minutes", type=float, default=15, help="duração (padrão: 15)")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="nome, ou parte, do microfone")
    parser.add_argument(
        "--output-dir", type=Path, default=DATA_DIR / "room_noise", help="pasta de destino"
    )
    arguments = parser.parse_args()
    if arguments.minutes <= 0:
        parser.error("--minutes precisa ser maior que zero")

    device = find_input_device(arguments.device)
    name = sounddevice.query_devices(device)["name"]
    print(INSTRUCTIONS.format(minutes=arguments.minutes, device=name))
    for remaining in (3, 2, 1):
        print(f"Começa em {remaining}...", flush=True)
        time.sleep(1)
    path = arguments.output_dir / f"room_{datetime.now():%Y%m%d_%H%M%S}.wav"
    meter = record(device, arguments.minutes * 60, path)
    print(f"\n\n{meter.summary()}\nSalvo em {path}")


if __name__ == "__main__":
    main()
