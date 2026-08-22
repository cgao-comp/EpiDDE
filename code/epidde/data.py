from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class DataBundle:
    """Bundle data loaders and dataset-level graph metadata."""

    loaders: Dict[str, DataLoader]
    num_nodes: int
    adjacency: torch.Tensor
    delay_prior: torch.Tensor
    delay_confidence: torch.Tensor
    split_points: Tuple[int, int]
    dataset_shape: Tuple[int, int]


def load_matrix(path: Path) -> np.ndarray:
    """Load a time-by-region or adjacency matrix from a CSV-style text file."""
    data = np.loadtxt(str(path), delimiter=",")
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    return data.astype(np.float32)


def normalize_adjacency(adj: np.ndarray, add_self_loop: bool = False) -> np.ndarray:
    """Apply row normalization to a non-negative adjacency matrix."""
    adj = np.asarray(adj, dtype=np.float32)
    if add_self_loop:
        adj = adj + np.eye(adj.shape[0], dtype=np.float32)
    degree = adj.sum(axis=1, keepdims=True)
    return adj / np.maximum(degree, 1e-8)


def load_adjacency(data_dir: Path, adj_name: Optional[str], num_nodes: int) -> torch.Tensor:
    """Load and validate an adjacency matrix for the requested dataset."""
    if adj_name is None:
        adj = np.ones((num_nodes, num_nodes), dtype=np.float32)
        np.fill_diagonal(adj, 0.0)
    else:
        adj = load_matrix(data_dir / f"{adj_name}.txt")
        if adj.shape != (num_nodes, num_nodes):
            raise ValueError(f"Adjacency shape {adj.shape} does not match num_nodes={num_nodes}")
        adj = np.maximum(adj, 0.0)
        np.fill_diagonal(adj, 0.0)
    return torch.from_numpy(normalize_adjacency(adj))


def _standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() + 1e-8)


def _lagged_growth_correlation(source: np.ndarray, target: np.ndarray, tau: int) -> float:
    """Measure standardized growth correlation at a non-negative delay."""
    if tau == 0:
        x, y = source, target
    else:
        x, y = source[:-tau], target[tau:]
    if x.size < 3:
        return 0.0
    return float(np.mean(_standardize(x) * _standardize(y)))


def compute_delay_priors(train_values: np.ndarray, tau_max: int) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate directed delay priors using training-period growth correlations."""
    if tau_max < 0:
        raise ValueError("tau_max must be non-negative")
    log_counts = np.log1p(np.clip(train_values, a_min=0.0, a_max=None))
    growth = np.diff(log_counts, axis=0)
    num_nodes = growth.shape[1]
    delays = np.zeros((num_nodes, num_nodes), dtype=np.int64)
    confidence = np.zeros((num_nodes, num_nodes), dtype=np.float32)

    for target in range(num_nodes):
        for source in range(num_nodes):
            candidates = range(1, tau_max + 1) if target == source and tau_max > 0 else range(tau_max + 1)
            correlations = [
                _lagged_growth_correlation(growth[:, source], growth[:, target], tau)
                for tau in candidates
            ]
            best_pos = int(np.argmax(correlations))
            best_tau = list(candidates)[best_pos]
            delays[target, source] = best_tau
            confidence[target, source] = np.float32(max(correlations[best_pos], 0.0))
    return delays, confidence


def split_origins(
    length: int,
    window: int,
    horizon: int,
    train_ratio: float = 0.5,
    val_ratio: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]:
    """Return forecast origins with every target wholly inside its split."""
    train_end = int(length * train_ratio)
    val_end = int(length * (train_ratio + val_ratio))
    origins = np.arange(window, length - horizon + 1, dtype=np.int64)
    train = origins[origins + horizon <= train_end]
    val = origins[(origins >= train_end) & (origins + horizon <= val_end)]
    test = origins[(origins >= val_end) & (origins + horizon <= length)]
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("window/horizon leave an empty chronological split")
    return train, val, test, (train_end, val_end)


def make_observation_mask(shape: Tuple[int, int], missing_rate: float, seed: int) -> np.ndarray:
    """Create a reproducible binary observation mask for irregular experiments."""
    if not 0.0 <= missing_rate < 1.0:
        raise ValueError("missing_rate must be in [0, 1)")
    mask = np.ones(shape, dtype=np.float32)
    if missing_rate == 0.0:
        return mask
    rng = np.random.default_rng(seed)
    mask[rng.random(shape) < missing_rate] = 0.0
    mask[0] = 1.0
    mask[-1] = 1.0
    return mask


def _solve_tridiagonal(
    lower: np.ndarray,
    diagonal: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Solve a non-singular tridiagonal system with the Thomas algorithm."""
    diagonal = np.asarray(diagonal, dtype=np.float64).copy()
    rhs = np.asarray(rhs, dtype=np.float64).copy()
    upper = np.asarray(upper, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    for index in range(1, diagonal.size):
        factor = lower[index - 1] / diagonal[index - 1]
        diagonal[index] -= factor * upper[index - 1]
        rhs[index] -= factor * rhs[index - 1]
    solution = np.empty_like(rhs)
    solution[-1] = rhs[-1] / diagonal[-1]
    for index in range(diagonal.size - 2, -1, -1):
        solution[index] = (rhs[index] - upper[index] * solution[index + 1]) / diagonal[index]
    return solution


def _natural_cubic_values(
    knot_times: np.ndarray,
    knot_values: np.ndarray,
    query_times: np.ndarray,
) -> np.ndarray:
    """Evaluate the natural cubic spline defined by irregular observation knots."""
    knot_times = np.asarray(knot_times, dtype=np.float64)
    knot_values = np.asarray(knot_values, dtype=np.float64)
    query_times = np.asarray(query_times, dtype=np.float64)
    if knot_times.size == 1:
        return np.full(query_times.shape, knot_values[0], dtype=np.float64)
    intervals = np.diff(knot_times)
    second = np.zeros(knot_times.size, dtype=np.float64)
    if knot_times.size > 2:
        slopes = np.diff(knot_values) / intervals
        diagonal = 2.0 * (intervals[:-1] + intervals[1:])
        off_diagonal = intervals[1:-1]
        rhs = 6.0 * np.diff(slopes)
        second[1:-1] = _solve_tridiagonal(off_diagonal, diagonal, off_diagonal, rhs)
    segment = np.searchsorted(knot_times, query_times, side="right") - 1
    segment = np.clip(segment, 0, knot_times.size - 2)
    left_time = knot_times[segment]
    right_time = knot_times[segment + 1]
    width = right_time - left_time
    left_weight = (right_time - query_times) / width
    right_weight = (query_times - left_time) / width
    return (
        left_weight * knot_values[segment]
        + right_weight * knot_values[segment + 1]
        + ((left_weight**3 - left_weight) * second[segment]
           + (right_weight**3 - right_weight) * second[segment + 1])
        * width**2
        / 6.0
    )


def interpolate_observed(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Interpolate each region directly from its observed natural-cubic knots."""
    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    if values.shape != mask.shape:
        raise ValueError("values and mask must have identical shapes")
    filled = np.empty_like(values)
    query_times = np.arange(values.shape[0], dtype=np.float64)
    for node in range(values.shape[1]):
        observed = np.flatnonzero(mask[:, node] > 0)
        if observed.size == 0:
            filled[:, node] = 0.0
            continue
        if observed.size == 1:
            filled[:, node] = values[observed[0], node]
            continue
        knot_times = observed.astype(np.float64)
        knot_values = values[observed, node].astype(np.float64)
        if observed[0] != 0:
            knot_times = np.insert(knot_times, 0, 0.0)
            knot_values = np.insert(knot_values, 0, knot_values[0])
        if observed[-1] != values.shape[0] - 1:
            knot_times = np.append(knot_times, float(values.shape[0] - 1))
            knot_values = np.append(knot_values, knot_values[-1])
        filled[:, node] = _natural_cubic_values(knot_times, knot_values, query_times)
    return filled


class EpidemicWindowDataset(Dataset):
    """Create causal history windows and future targets for epidemic forecasting."""

    def __init__(
        self,
        raw_counts: np.ndarray,
        origins: np.ndarray,
        window: int,
        horizon: int,
        observation_mask: np.ndarray,
    ) -> None:
        self.raw_counts = np.clip(raw_counts.astype(np.float32), a_min=0.0, a_max=None)
        self.log_counts = np.log1p(self.raw_counts)
        self.origins = origins.astype(np.int64)
        self.window = int(window)
        self.horizon = int(horizon)
        self.observation_mask = observation_mask.astype(np.float32)
        controls = []
        masks = []
        for origin in self.origins:
            start = int(origin) - self.window
            window_mask = self.observation_mask[start:int(origin)].copy()
            controls.append(interpolate_observed(self.log_counts[start:int(origin)], window_mask))
            masks.append(window_mask)
        self.controls = np.stack(controls)
        self.masks = np.stack(masks)

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, item: int):
        origin = int(self.origins[item])
        mask = self.masks[item].copy()
        control = self.controls[item].copy()
        target_log = self.log_counts[origin : origin + self.horizon].copy()
        target_raw = self.raw_counts[origin : origin + self.horizon].copy()
        return (
            torch.from_numpy(control),
            torch.from_numpy(mask),
            torch.from_numpy(target_log),
            torch.from_numpy(target_raw),
            torch.tensor(origin, dtype=torch.long),
        )


def make_dataloaders(
    data_dir: Path,
    dataset: str,
    adj_name: Optional[str],
    window: int,
    horizon: int,
    batch_size: int,
    tau_max: int = 3,
    train_ratio: float = 0.5,
    val_ratio: float = 0.2,
    missing_rate: float = 0.0,
    seed: int = 0,
    num_workers: int = 0,
) -> DataBundle:
    """Build chronological data loaders and training-only delay priors."""
    raw = load_matrix(data_dir / f"{dataset}.txt")
    raw = np.clip(raw, a_min=0.0, a_max=None)
    train_idx, val_idx, test_idx, split_points = split_origins(
        len(raw), window, horizon, train_ratio, val_ratio
    )
    observation_mask = make_observation_mask(raw.shape, missing_rate, seed + 10_000)
    train_end = split_points[0]
    prior_values = interpolate_observed(raw[:train_end], observation_mask[:train_end])
    delay_prior, delay_confidence = compute_delay_priors(prior_values, tau_max=tau_max)

    datasets = {
        "train": EpidemicWindowDataset(raw, train_idx, window, horizon, observation_mask),
        "val": EpidemicWindowDataset(raw, val_idx, window, horizon, observation_mask),
        "test": EpidemicWindowDataset(raw, test_idx, window, horizon, observation_mask),
    }
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        split: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=split == "train",
            drop_last=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator if split == "train" else None,
        )
        for split, ds in datasets.items()
    }
    return DataBundle(
        loaders=loaders,
        num_nodes=raw.shape[1],
        adjacency=load_adjacency(data_dir, adj_name, raw.shape[1]),
        delay_prior=torch.from_numpy(delay_prior),
        delay_confidence=torch.from_numpy(delay_confidence),
        split_points=split_points,
        dataset_shape=tuple(raw.shape),
    )
