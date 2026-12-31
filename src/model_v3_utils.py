"""Pickle-safe shared wrappers for Model V3 ensembles and probability calibrators."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


class SoftVoteBinaryEnsemble:
    """Weighted soft-voting wrapper over fitted binary sklearn pipelines."""

    def __init__(self, pipelines: list[tuple[str, Any]], weights: list[float] | None = None):
        self.pipelines = pipelines
        if weights is None:
            self.weights = [1.0 / len(pipelines)] * len(pipelines)
        else:
            total = sum(weights)
            self.weights = [w / total for w in weights]
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        avg_p1 = np.zeros(len(X), dtype=float)
        for (_, pipe), w in zip(self.pipelines, self.weights):
            avg_p1 += w * pipe.predict_proba(X)[:, 1]
        avg_p1 = np.clip(avg_p1, 0.0, 1.0)
        return np.column_stack([1.0 - avg_p1, avg_p1])

    @property
    def named_steps(self) -> dict[str, Any]:
        # Expose first LightGBM pipeline's prep/model for TreeSHAP support when available
        for _, pipe in self.pipelines:
            if hasattr(pipe, "named_steps") and hasattr(pipe.named_steps.get("model"), "booster_"):
                return pipe.named_steps
        return self.pipelines[0][1].named_steps


def apply_calibrator_array(probs: np.ndarray, cal_spec: dict[str, Any] | None) -> np.ndarray:
    """Apply saved V3 calibrator (`raw`, `temperature`, `platt`, or `isotonic`) to probability array."""
    p = np.asarray(probs, dtype=float)
    if not cal_spec or cal_spec.get("type") == "raw":
        return p
    ctype = cal_spec["type"]
    if ctype == "temperature":
        eps = float(cal_spec.get("eps", 1e-4))
        c = np.clip(p, eps, 1.0 - eps)
        logits = np.log(c / (1.0 - c)) / float(cal_spec["temperature"])
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    if ctype == "platt":
        eps = float(cal_spec.get("eps", 1e-4))
        c = np.clip(p, eps, 1.0 - eps)
        logits = np.log(c / (1.0 - c))
        z = float(cal_spec["coef"]) * logits + float(cal_spec["intercept"])
        return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    if ctype == "isotonic":
        return np.clip(cal_spec["model"].predict(p), 0.0, 1.0)
    raise ValueError(f"Unknown calibrator type: {ctype}")


def apply_calibrator_scalar(raw_prob: float, cal_spec: dict[str, Any] | None) -> float:
    """Scalar version of `apply_calibrator_array` for fast single-URL inference."""
    if not cal_spec or cal_spec.get("type") == "raw":
        return float(raw_prob)
    ctype = cal_spec["type"]
    if ctype == "temperature":
        eps = float(cal_spec.get("eps", 1e-4))
        c = min(max(float(raw_prob), eps), 1.0 - eps)
        z = math.log(c / (1.0 - c)) / float(cal_spec["temperature"])
        z = min(max(z, -40.0), 40.0)
        return 1.0 / (1.0 + math.exp(-z))
    if ctype == "platt":
        eps = float(cal_spec.get("eps", 1e-4))
        c = min(max(float(raw_prob), eps), 1.0 - eps)
        z = float(cal_spec["coef"]) * math.log(c / (1.0 - c)) + float(cal_spec["intercept"])
        z = min(max(z, -40.0), 40.0)
        return 1.0 / (1.0 + math.exp(-z))
    return float(apply_calibrator_array(np.array([raw_prob]), cal_spec)[0])
