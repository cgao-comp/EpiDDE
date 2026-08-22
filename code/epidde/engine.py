from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import compute_metrics


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _move(batch, device: torch.device):
    control, mask, target_log, target_raw, origin = batch
    return (
        control.to(device=device, dtype=torch.float32, non_blocking=True),
        mask.to(device=device, dtype=torch.float32, non_blocking=True),
        target_log.to(device=device, dtype=torch.float32, non_blocking=True),
        target_raw.to(device=device, dtype=torch.float32, non_blocking=True),
        origin,
    )


def forecasting_loss(
    prediction_log: torch.Tensor,
    target_log: torch.Tensor,
    huber_delta: float,
) -> torch.Tensor:
    """Return the log-count Huber objective used by the released model."""

    return F.huber_loss(
        prediction_log,
        target_log,
        delta=huber_delta,
        reduction="mean",
    )


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    train: bool,
    huber_delta: float,
) -> float:
    """Run one epoch and return mean log-count Huber loss."""
    model.train(train)
    total = 0.0
    count = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            control, mask, target_log, _, _ = _move(batch, device)
            prediction_log = model(control, mask)
            loss = forecasting_loss(prediction_log, target_log, huber_delta)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            total += float(loss.detach()) * control.size(0)
            count += control.size(0)
    return total / max(count, 1)


@torch.no_grad()
def predict(model, loader, device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return infection-count predictions, targets, and forecast origins."""
    model.eval()
    predictions, targets, origins = [], [], []
    for batch in loader:
        control, mask, _, target_raw, origin = _move(batch, device)
        prediction_log = model(control, mask)
        predictions.append(torch.expm1(prediction_log).clamp_min(0.0).cpu().numpy())
        targets.append(target_raw.cpu().numpy())
        origins.append(origin.numpy())
    return (
        np.concatenate(predictions),
        np.concatenate(targets),
        np.concatenate(origins),
    )


def train_model(
    model,
    bundle,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    output_dir: Path,
    patience: int = 20,
    huber_delta: float = 1.0,
    run_config: Dict | None = None,
) -> Dict[str, float]:
    """Train with early stopping and evaluate the best checkpoint on the test split."""
    output_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = None
    best_val = float("inf")
    stale = 0
    history = []
    started = time.time()

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model,
            bundle.loaders["train"],
            optimizer,
            device,
            True,
            huber_delta,
        )
        val_loss = run_epoch(
            model,
            bundle.loaders["val"],
            None,
            device,
            False,
            huber_delta,
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch={epoch:03d} train={train_loss:.6f} val={val_loss:.6f}", flush=True)
        if stale >= patience:
            break

    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)
    predictions, targets, origins = predict(model, bundle.loaders["test"], device)
    metrics = compute_metrics(predictions.reshape(-1), targets.reshape(-1), peak_threshold=None)
    metrics.update(
        {
            "best_val_loss": float(best_val),
            "epochs_trained": len(history),
            "runtime_seconds": time.time() - started,
        }
    )

    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
            ],
        )
        writer.writeheader()
        writer.writerows(history)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    if run_config is not None:
        with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
            json.dump(run_config, handle, indent=2, default=str)
    np.savez_compressed(
        output_dir / "predictions.npz",
        prediction=predictions,
        ground_truth=targets,
        forecast_origin=origins,
    )
    torch.save(best_state, output_dir / "best_model.pt")
    return metrics
