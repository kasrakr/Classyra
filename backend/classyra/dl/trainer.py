"""The training loop: forward, loss, backpropagation, optimizer step, validation, checkpoints.

It knows nothing about the database or the web. Progress goes out through `report`, and `stop` is called
between batches so that the caller can cancel by raising.
"""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from classyra.ml import metrics


def seed_everything(seed: int, deterministic: bool) -> dict:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    torch.backends.cudnn.benchmark = not deterministic
    return {"seed": seed, "deterministic_algorithms": deterministic, "warn_only": deterministic,
            "data_loader_workers": 0}


def devices() -> list[dict]:
    result = [{"key": "cpu", "name": "CPU"}]
    if torch.cuda.is_available():
        result.append({"key": "cuda", "name": torch.cuda.get_device_name(0)})
    return result


def resolve_device(wanted: str) -> torch.device:
    if wanted == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but PyTorch finds no usable GPU on this computer.")
    if wanted == "auto":
        wanted = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(wanted)


def loss_for(task: str, y_train: torch.Tensor, outputs: int, weighted: bool) -> tuple[nn.Module, list | None]:
    """BCEWithLogits for binary and multilabel, cross-entropy for multiclass. Weights come from training targets."""
    weights = None
    if task == "multiclass":
        if weighted:
            counts = torch.bincount(y_train, minlength=outputs).float()
            present = counts > 0
            weights = torch.where(present, len(y_train) / (present.sum() * counts.clamp(min=1)), torch.zeros(outputs))
        return nn.CrossEntropyLoss(weight=weights), None if weights is None else weights.tolist()
    if weighted:
        positive = y_train.sum(dim=0)
        weights = torch.where(positive > 0, (len(y_train) - positive) / positive.clamp(min=1), torch.ones(outputs))
    return nn.BCEWithLogitsLoss(pos_weight=weights), None if weights is None else weights.tolist()


def optimizer_for(options: dict, parameters) -> torch.optim.Optimizer:
    rate, decay = options["learning_rate"], options["weight_decay"]
    if options["optimizer"] == "sgd":
        return torch.optim.SGD(parameters, lr=rate, weight_decay=decay, momentum=options["momentum"])
    kind = torch.optim.Adam if options["optimizer"] == "adam" else torch.optim.AdamW
    return kind(parameters, lr=rate, weight_decay=decay)


def scheduler_for(options: dict, optimizer):
    name, schedulers = options["scheduler"], torch.optim.lr_scheduler
    if name == "cosine":
        return schedulers.CosineAnnealingLR(optimizer, T_max=options["epochs"])
    if name == "step":
        return schedulers.StepLR(optimizer, step_size=max(1, options["epochs"] // 3), gamma=0.1)
    if name == "plateau":
        return schedulers.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    return None


def train_step(model, inputs, y, loss_function, optimizer, clip: float, scaler=None, amp: bool = False) -> float:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(inputs.device.type, enabled=amp):
        loss = loss_function(model(inputs), y)
    if not torch.isfinite(loss):
        raise ValueError("The loss became infinite or not a number. Lower the learning rate or turn on gradient clipping.")
    if scaler is None:
        loss.backward()
        if clip:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
    else:
        scaler.scale(loss).backward()
        if clip:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(optimizer)
        scaler.update()
    return float(loss.detach())


def predict(model, dataset, batch_size: int, device, stop=lambda: None) -> torch.Tensor:
    """Logits for every sample, in order."""
    model.eval()
    blocks = []
    with torch.inference_mode():
        for inputs, _ in DataLoader(dataset, batch_size=batch_size):
            stop()
            blocks.append(model(inputs.to(device)).float().cpu())
    return torch.cat(blocks)


def outputs(logits: torch.Tensor, task: str, positive: int | None) -> tuple[np.ndarray, np.ndarray]:
    """(predictions, probabilities with one column per class) from raw logits."""
    if task == "multilabel":
        probabilities = torch.sigmoid(logits).numpy()
        return (probabilities >= 0.5).astype(int), probabilities
    if task == "binary":
        p = torch.sigmoid(logits[:, 0]).numpy()
        probabilities = np.zeros((len(p), 2))
        probabilities[:, positive], probabilities[:, 1 - positive] = p, 1 - p
        return np.where(p >= 0.5, positive, 1 - positive), probabilities
    probabilities = torch.softmax(logits, dim=1).numpy()
    return probabilities.argmax(axis=1), probabilities


def score(logits: torch.Tensor, task: str, truth: np.ndarray, classes: list[str], positive: int | None) -> dict:
    """The same reports as the classical engine; `truth` is class indices or an indicator matrix."""
    predicted, probabilities = outputs(logits, task, positive)
    if task == "multilabel":
        return metrics.multi_label(truth, predicted, probabilities, classes, probabilities=True)
    return metrics.single_label(truth, predicted, probabilities, True, classes, positive)


class Trainer:
    def __init__(self, model, train_set, val_set, task: str, options: dict, loss_function, device,
                 evaluate, save, report=lambda event: None, stop=lambda: None, log=lambda message: None):
        """`evaluate(logits)` returns a metric report for the validation rows.
        `save(path_name, state)` writes a checkpoint."""
        self.model, self.options, self.device = model.to(device), options, device
        self.train_set, self.val_set, self.task = train_set, val_set, task
        self.loss_function = loss_function.to(device)
        self.evaluate, self.save, self.report, self.stop, self.log = evaluate, save, report, stop, log
        self.optimizer = optimizer_for(options, [p for p in model.parameters() if p.requires_grad])
        self.scheduler = scheduler_for(options, self.optimizer)
        self.amp = options["mixed_precision"] and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if self.amp else None
        self.history: list[dict] = []
        self.best, self.best_epoch, self.waited = None, 0, 0
        self.generator = torch.Generator().manual_seed(options["seed"])

    def resume(self, state: dict) -> None:
        """Continues where a checkpoint left off, including the random generators."""
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        if self.scaler is not None and state["scaler"]:
            self.scaler.load_state_dict(state["scaler"])
        self.history = list(state["history"])
        self.best, self.best_epoch, self.waited = state["best"], state["best_epoch"], state["waited"]
        rng = state["rng"]
        self.generator.set_state(rng["loader"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"])
        augmenter = getattr(self.train_set, "rng", None)
        if augmenter is not None and rng["augment"] is not None:
            augmenter.bit_generator.state = rng["augment"]

    def _loader(self):
        size = self.options["batch_size"]
        # Batch normalization cannot use a batch of one, so a lone last row is skipped in that epoch.
        return DataLoader(self.train_set, batch_size=size, shuffle=True, generator=self.generator,
                          drop_last=len(self.train_set) % size == 1 and len(self.train_set) > 1)

    def _monitored(self, row: dict) -> float | None:
        name = self.options["monitor"]
        return row["val_loss"] if name == "val_loss" else row["val_metrics"].get(name)

    def fit(self) -> dict:
        options, loader = self.options, self._loader()
        started = time.monotonic()
        reported = 0.0
        spent = self.history[-1]["elapsed"] if self.history else 0.0
        lower_is_better = options["monitor"] == "val_loss"
        stopped_early = bool(options["early_stopping"] and self.history and self.waited >= options["patience"])
        first = options["epochs"] + 1 if stopped_early else len(self.history) + 1
        for epoch in range(first, options["epochs"] + 1):
            self.model.train()
            total, seen = 0.0, 0
            rate = self.optimizer.param_groups[0]["lr"]
            for step, (inputs, y) in enumerate(loader, 1):
                self.stop()
                loss = train_step(self.model, inputs.to(self.device), y.to(self.device), self.loss_function,
                                  self.optimizer, options["grad_clip"], self.scaler, self.amp)
                total += loss * len(y)
                seen += len(y)
                now = time.monotonic()
                if now - reported >= 0.5 or step == len(loader):
                    reported = now
                    self.report({"kind": "step", "phase": "training", "epoch": epoch, "epochs": options["epochs"],
                                 "step": step, "steps": len(loader), "loss": loss, "lr": rate,
                                 "elapsed": now - started})
            row = {"epoch": epoch, "train_loss": total / max(seen, 1), "val_loss": None, "val_metrics": {}, "lr": rate}
            if self.val_set is not None:
                self.report({"kind": "phase", "phase": "validating", "epoch": epoch, "epochs": options["epochs"]})
                logits = predict(self.model, self.val_set, options["batch_size"], self.device, self.stop)
                with torch.inference_mode():
                    row["val_loss"] = float(self.loss_function(logits.to(self.device), self.val_set.y.to(self.device)))
                row["val_metrics"] = {m["name"]: m["value"] for m in self.evaluate(logits)["metrics"]
                                      if m["value"] is not None}
            if self.scheduler is not None:
                if options["scheduler"] == "plateau":
                    self.scheduler.step(row["val_loss"] if row["val_loss"] is not None else row["train_loss"])
                else:
                    self.scheduler.step()
            row["elapsed"] = spent + time.monotonic() - started
            self.history.append(row)

            improved = True  # without validation, the newest epoch is the one kept
            if self.val_set is not None:
                value = self._monitored(row)
                if value is None:
                    raise ValueError(f"{options['monitor']} is not defined on the validation rows. Monitor val_loss.")
                improved = self.best is None or (value < self.best if lower_is_better else value > self.best)
                if improved:
                    self.best = float(value)
            self.waited = 0 if improved else self.waited + 1
            if improved:
                self.best_epoch = epoch
            state = self.state(epoch)
            self.save("last", state)
            if improved:
                self.save("best", state)
            self.report({"kind": "epoch"} | row | {"best": improved})
            self.log(f"Epoch {epoch}/{options['epochs']}: training loss {row['train_loss']:.4f}"
                     + (f", validation loss {row['val_loss']:.4f}" if row["val_loss"] is not None else "")
                     + (" (best so far)" if improved and self.val_set is not None else ""))
            if options["early_stopping"] and self.waited >= options["patience"]:
                stopped_early = True
                self.log(f"Early stopping: {options['monitor']} has not improved for {self.waited} epochs.")
                break
        return {"history": self.history, "best_epoch": self.best_epoch, "best_value": self.best,
                "epochs_run": len(self.history), "stopped_early": stopped_early,
                "seconds": time.monotonic() - started, "mixed_precision": self.amp}

    def state(self, epoch: int) -> dict:
        return {"epoch": epoch, "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "scheduler": None if self.scheduler is None else self.scheduler.state_dict(),
                "scaler": None if self.scaler is None else self.scaler.state_dict(),
                # Through JSON so that only plain Python values are stored.
                "history": json.loads(json.dumps(self.history)), "best": self.best, "best_epoch": self.best_epoch,
                "waited": self.waited, "rng": self._rng()}

    def _rng(self) -> dict:
        augmenter = getattr(self.train_set, "rng", None)
        return {"loader": self.generator.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
                "augment": None if augmenter is None else augmenter.bit_generator.state}


def checkpoint_save(path: Path, content: dict) -> None:
    """Atomic. Only tensors and plain Python values, so that loading never needs unpickling of objects."""
    partial = path.with_name(path.name + ".part")
    torch.save(content, partial)
    partial.replace(path)
