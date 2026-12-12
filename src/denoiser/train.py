"""Train the denoiser: uv run python -m denoiser.train configs/base.yaml [--resume] [--set k=v]

`init_from` in the config starts a new run from the weights of another checkpoint.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from denoiser.model import Denoiser, ModelConfig, enhance_wave
from denoiser.model.checkpoint import load_model
from denoiser.model.data_source import open_loader, resolve_source
from denoiser.model.losses import DenoisingLoss
from denoiser.model.metrics import (
    attenuation,
    impact_attenuation,
    is_mixture,
    is_speech,
    pause_attenuation,
    si_sdr,
)


def load_config(path: Path, overrides: list[str]) -> dict:
    """Overrides look like `optimiser.max_steps=500`; the key must already exist."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for override in overrides:
        dotted, _, value = override.partition("=")
        *parents, leaf = dotted.split(".")
        section = config
        for parent in parents:
            section = section[parent]
        if leaf not in section:
            raise KeyError(f"{dotted} is not a setting in {path}")
        section[leaf] = yaml.safe_load(value)
    return config


def learning_rate(step: int, options: dict) -> float:
    peak, final = options["learning_rate"], options["final_learning_rate"]
    warmup = options["warmup_steps"]
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, options["max_steps"] - warmup))
    return final + 0.5 * (peak - final) * (1 + math.cos(math.pi * progress))


class RunLog:
    def __init__(self, run_dir: Path) -> None:
        self._tensorboard = SummaryWriter(str(run_dir))
        self._lines = (run_dir / "log.jsonl").open("a", encoding="utf-8")

    def write(self, event: str, step: int, **fields: float | str) -> None:
        line = json.dumps({"event": event, "step": step, **fields})
        print(line, flush=True)
        self._lines.write(line + "\n")
        self._lines.flush()
        for name, value in fields.items():
            if not isinstance(value, str):
                self._tensorboard.add_scalar(f"{event}/{name}", value, step)


class Trainer:
    def __init__(self, config: dict, resume: bool) -> None:
        self.config = config
        self.run_dir = Path(config["run_dir"])
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(config["device"])
        torch.manual_seed(config["data"]["seed"])
        torch.backends.cudnn.benchmark = True

        self.model = Denoiser(ModelConfig(**config["model"])).to(self.device)
        self.loss = DenoisingLoss(**config["loss"]).to(self.device)
        self.optimiser = torch.optim.AdamW(
            self._parameter_groups(), betas=(0.9, 0.98), fused=self.device.type == "cuda"
        )
        self.step = 0
        self.best = math.inf
        if resume:
            self._restore(self.run_dir / "last.pt")
        elif (self.run_dir / "last.pt").exists():
            raise FileExistsError(
                f"{self.run_dir} already holds a run: pass --resume or --set run_dir=..."
            )
        elif config["init_from"]:
            weights, _ = load_model(Path(config["init_from"]), config["device"])
            self.model.load_state_dict(weights.state_dict())
        self.log = RunLog(self.run_dir)

    def _parameter_groups(self) -> list[dict]:
        """Weight decay on matrices only."""
        parameters = list(self.model.parameters())
        return [
            {
                "params": [p for p in parameters if p.ndim > 1],
                "weight_decay": self.config["optimiser"]["weight_decay"],
            },
            {"params": [p for p in parameters if p.ndim <= 1], "weight_decay": 0.0},
        ]

    def _restore(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model"])
        self.optimiser.load_state_dict(checkpoint["optimiser"])
        self.step = checkpoint["step"]
        self.best = checkpoint["best"]

    def _save(self, name: str) -> None:
        partial = self.run_dir / f"{name}.partial"
        torch.save(
            {
                "model": self.model.state_dict(),
                "model_config": self.model.config.to_dict(),
                "optimiser": self.optimiser.state_dict(),
                "step": self.step,
                "best": self.best,
            },
            partial,
        )
        partial.replace(self.run_dir / f"{name}.pt")

    def _forward(self, batch: dict) -> tuple[torch.Tensor, ...]:
        noisy = batch["noisy"].to(self.device, non_blocking=True)
        clean = batch["clean"].to(self.device, non_blocking=True)
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.config["bf16"]):
            enhanced = enhance_wave(self.model, noisy)
        return noisy, clean, enhanced

    def _update(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        options = self.config["optimiser"]
        for group in self.optimiser.param_groups:
            group["lr"] = learning_rate(self.step, options)
        noisy, clean, enhanced = self._forward(batch)
        loss = self.loss(enhanced, clean, noisy)
        self.optimiser.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), options["clip_norm"], error_if_nonfinite=True
        )
        self.optimiser.step()
        return loss.detach(), norm

    @torch.inference_mode()
    def validate(self, batches: list[dict]) -> dict[str, float]:
        self.model.eval()
        losses, before, after, untouched, quiet = [], [], [], [], []
        segments = 0
        for batch in batches:
            noisy, clean, enhanced = self._forward(batch)
            losses.append(self.loss(enhanced, clean, noisy) * len(noisy))
            segments += len(noisy)
            speech, mixture = is_speech(clean), is_mixture(noisy, clean)
            score = si_sdr(enhanced, clean)
            before.append(si_sdr(noisy, clean)[mixture])
            after.append(score[mixture])
            untouched.append(score[speech & ~mixture])
            quiet.append(attenuation(noisy, enhanced)[~speech])
        self.model.train()
        groups = {
            "si_sdr_noisy": torch.cat(before),
            "si_sdr_enhanced": torch.cat(after),
            "si_sdr_improvement": torch.cat(after) - torch.cat(before),
            "si_sdr_clean_input": torch.cat(untouched),
            "noise_only_attenuation_db": torch.cat(quiet),
        }
        means = {name: values.mean().item() for name, values in groups.items() if len(values)}
        return {"loss": torch.stack(losses).sum().item() / segments, **means}

    @torch.inference_mode()
    def validate_impact(self, batches: list[dict], in_pause: bool = False) -> dict[str, float]:
        """Loss and scores on impacts over speech, or inside a pause of it with `in_pause`.

        The attenuation skips rows without impact frames.
        """
        self.model.eval()
        losses, before, after, reduced = [], [], [], []
        for batch in batches:
            noisy, clean, enhanced = self._forward(batch)
            losses.append(self.loss(enhanced, clean, noisy) * len(noisy))
            before.append(si_sdr(noisy, clean))
            after.append(si_sdr(enhanced, clean))
            impact = batch["impact"].to(self.device)
            if in_pause:
                reduced.append(pause_attenuation(clean, noisy, enhanced.float(), impact))
            else:
                reduced.append(impact_attenuation(clean, enhanced.float(), impact))
        self.model.train()
        segments = sum(len(batch["noisy"]) for batch in batches)
        before, after, reduced = torch.cat(before), torch.cat(after), torch.cat(reduced)
        return {
            "loss": torch.stack(losses).sum().item() / segments,
            "si_sdr_noisy": before.mean().item(),
            "si_sdr_enhanced": after.mean().item(),
            "si_sdr_improvement": (after - before).mean().item(),
            ("pause" if in_pause else "impact") + "_attenuation_db": reduced.nanmean().item(),
        }

    def _validate_and_save(
        self, batches: list[dict], impact_batches: list[dict], pause_batches: list[dict]
    ) -> None:
        """`best` follows the loss over every validation set in use, weighted by its size."""
        result = self.validate(batches)
        self.log.write("validation", self.step, **result)
        segments = sum(len(batch["noisy"]) for batch in batches)
        total = result["loss"] * segments
        for name, extra in (("impact", impact_batches), ("pause", pause_batches)):
            if not extra:
                continue
            scores = self.validate_impact(extra, in_pause=name == "pause")
            self.log.write(f"{name}_validation", self.step, **scores)
            count = sum(len(batch["noisy"]) for batch in extra)
            total += scores["loss"] * count
            segments += count
        loss = total / segments
        if loss < self.best:
            self.best = loss
            self._save("best")
        self._save("last")

    def run(self, max_minutes: float | None) -> None:
        config, options = self.config, self.config["optimiser"]
        data = dict(config["data"])
        source, validation_workers = data.pop("source"), data.pop("validation_workers")
        # The split is fixed, so it is read once: the data lives on a slow disk.
        validation = list(
            open_loader(source, split="val", **data | {"num_workers": validation_workers})
        )
        impact_validation, pause_validation = [], []
        if data.get("impact") is not None:
            extra = data | {"num_workers": validation_workers}
            impact_validation = list(open_loader(source, split="val_impact", **extra))
            if data["impact"].get("pause_chance"):
                pause_validation = list(open_loader(source, split="val_pause", **extra))
        # A resumed run continues with mixes it has not seen yet.
        train = iter(
            open_loader(source, split="train", **data | {"seed": data["seed"] + self.step})
        )
        self.log.write(
            "start",
            self.step,
            data=resolve_source(source),
            parameters=sum(p.numel() for p in self.model.parameters()),
        )
        self._validate_and_save(validation, impact_validation, pause_validation)
        self.model.train()

        started = window_start = time.perf_counter()
        losses, norms, waiting = [], [], 0.0
        while self.step < options["max_steps"]:
            asked = time.perf_counter()
            batch = next(train)
            waiting += time.perf_counter() - asked
            loss, norm = self._update(batch)
            losses.append(loss)
            norms.append(norm)
            self.step += 1
            if self.step % config["log_every"] == 0:
                mean_loss = torch.stack(losses).mean().item()  # waits for the GPU
                elapsed = time.perf_counter() - window_start
                self.log.write(
                    "train",
                    self.step,
                    loss=mean_loss,
                    gradient_norm=torch.stack(norms).mean().item(),
                    learning_rate=learning_rate(self.step - 1, options),
                    segments_per_second=len(losses) * config["data"]["batch_size"] / elapsed,
                    data_wait_fraction=waiting / elapsed,
                    gpu_memory_gb=torch.cuda.max_memory_reserved() / 2**30,
                )
                losses, norms, waiting = [], [], 0.0
                window_start = time.perf_counter()
            if self.step % config["validate_every"] == 0:
                paused = time.perf_counter()
                self._validate_and_save(validation, impact_validation, pause_validation)
                window_start += time.perf_counter() - paused
            if max_minutes and time.perf_counter() - started > max_minutes * 60:
                break
        if self.step % config["validate_every"]:
            self._validate_and_save(validation, impact_validation, pause_validation)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true", help="continue from run_dir/last.pt")
    parser.add_argument("--max-minutes", type=float, help="stop early, after a validation")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
    arguments = parser.parse_args()
    trainer = Trainer(load_config(arguments.config, arguments.overrides), arguments.resume)
    trainer.run(arguments.max_minutes)


if __name__ == "__main__":
    main()
