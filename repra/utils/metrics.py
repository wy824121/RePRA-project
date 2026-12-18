import numpy as np
from typing import Dict, Tuple

def MAE(pred: np.ndarray, true: np.ndarray) -> float:

    return np.mean(np.abs(pred - true))

def MSE(pred: np.ndarray, true: np.ndarray) -> float:

    return np.mean((pred - true) ** 2)

def RMSE(pred: np.ndarray, true: np.ndarray) -> float:

    return np.sqrt(MSE(pred, true))

def MAPE(pred: np.ndarray, true: np.ndarray) -> float:

    return np.mean(np.abs(100 * (pred - true) / (true + 1e-8)))

def SMAPE(pred: np.ndarray, true: np.ndarray) -> float:

    return np.mean(
        200 * np.abs(pred - true) / (np.abs(pred) + np.abs(true) + 1e-8)
    )

def R2_score(pred: np.ndarray, true: np.ndarray) -> float:

    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - np.mean(true)) ** 2)

    if ss_tot < 1e-12:
        return 0.0

    return 1.0 - ss_res / ss_tot

def ND(pred: np.ndarray, true: np.ndarray) -> float:

    return np.mean(np.abs(true - pred)) / (np.mean(np.abs(true)) + 1e-8)

def compute_metrics(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:

    pred = np.asarray(pred).flatten()
    true = np.asarray(true).flatten()

    return {
        "mae": MAE(pred, true),
        "mse": MSE(pred, true),
        "rmse": RMSE(pred, true),
        "mape": MAPE(pred, true),
        "smape": SMAPE(pred, true),
        "r2": R2_score(pred, true),
        "nd": ND(pred, true),
    }

def compute_peak_metrics(
    pred: np.ndarray,
    true: np.ndarray,
    peak_percentile: float = 90.0,
) -> Dict[str, float]:

    pred = np.asarray(pred)
    true = np.asarray(true)
    if true.shape != pred.shape:
        raise ValueError(f"pred and true shape mismatch: {pred.shape} vs {true.shape}")
    if true.ndim == 1:
        true_samples = true.reshape(-1, 1)
        pred_samples = pred.reshape(-1, 1)
    else:
        true_samples = true.reshape(true.shape[0], -1)
        pred_samples = pred.reshape(pred.shape[0], -1)

    amplitudes = np.mean(np.abs(true_samples), axis=1)
    threshold = np.percentile(amplitudes, peak_percentile)
    sample_mask = amplitudes >= threshold

    if sample_mask.sum() == 0:
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "peak_count": 0}

    pred_peak = pred_samples[sample_mask].flatten()
    true_peak = true_samples[sample_mask].flatten()

    return {
        "mae": MAE(pred_peak, true_peak),
        "rmse": RMSE(pred_peak, true_peak),
        "r2": R2_score(pred_peak, true_peak),
        "peak_count": int(sample_mask.sum()),
        "peak_threshold": float(threshold),
    }
