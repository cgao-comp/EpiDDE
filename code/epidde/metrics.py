from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def compute_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    peak_threshold: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute RMSE, PCC, CCC, MAPE, and an optional peak error."""
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    error = prediction - target
    rmse = float(np.sqrt(np.mean(error**2)))
    pred_mean, target_mean = prediction.mean(), target.mean()
    pred_std, target_std = prediction.std(), target.std()
    covariance = np.mean((prediction - pred_mean) * (target - target_mean))
    pcc = float(covariance / (pred_std * target_std + 1e-12))
    ccc = float(2.0 * covariance / (pred_std**2 + target_std**2 + (pred_mean - target_mean) ** 2 + 1e-12))
    mape = float(np.mean(np.abs(error) / np.maximum(np.abs(target), 1.0)) * 100.0)
    result = {"rmse": rmse, "pcc": pcc, "ccc": ccc, "mape": mape}
    if peak_threshold is not None:
        threshold = np.asarray(peak_threshold).reshape(-1)
        result["peak_error"] = float(np.mean(np.abs(error[target >= threshold])))
    return result
