"""Temperature scaling + expected calibration error (deployed-path-safe calibration).

Temperature scaling (Guo et al. 2017) fits a single scalar T on a validation split
and divides the logits by it: ``sigmoid(logit / T)``. It is a post-hoc, single-
forward-pass calibration (no extra inference cost on Orin) and the fitted T ships
in the bundle manifest. The classifier's pre-gate decision is only safe if its
probabilities are calibrated, so this backs the cascade gate.

All functions operate on numpy arrays and are data-independent / unit-tested.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def temperature_scaled_probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Return ``sigmoid(logits / temperature)`` as a flat float array."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    return _sigmoid(z / float(temperature))


def fit_temperature(
    logits: np.ndarray, labels: np.ndarray, max_iter: int = 200, lr: float = 0.01
) -> float:
    """Fit the NLL-minimizing temperature for binary logits via LBFGS.

    Args:
        logits: Raw classifier logits, shape ``(N,)`` or ``(N,1)``.
        labels: Binary labels in {0,1}, shape ``(N,)``.
        max_iter: LBFGS max iterations.
        lr: LBFGS learning rate.

    Returns:
        The fitted temperature ``T > 0`` (``>1`` softens over-confident logits).
    """
    import torch

    z = torch.as_tensor(np.asarray(logits, dtype=np.float32).reshape(-1))
    y = torch.as_tensor(np.asarray(labels, dtype=np.float32).reshape(-1))
    # Optimize log T so T = exp(logT) stays strictly positive.
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=lr, max_iter=max_iter)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = loss_fn(z / torch.exp(log_t), y)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(torch.exp(log_t).item())


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute the expected calibration error (equal-width confidence bins).

    Args:
        probs: Predicted positive-class probabilities, shape ``(N,)``.
        labels: Binary labels in {0,1}, shape ``(N,)``.
        n_bins: Number of equal-width bins over [0, 1].

    Returns:
        ECE in [0, 1]: the sample-weighted gap between confidence and accuracy.
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    # Confidence is distance of the prediction from the decision boundary.
    confidence = np.where(p >= 0.5, p, 1.0 - p)
    correct = (p >= 0.5).astype(np.float64) == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (confidence > lo) & (confidence <= hi)
        count = int(in_bin.sum())
        if count == 0:
            continue
        bin_acc = float(correct[in_bin].mean())
        bin_conf = float(confidence[in_bin].mean())
        ece += (count / n) * abs(bin_acc - bin_conf)
    return ece
