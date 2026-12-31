"""Loader and inference wrapper for the saved phishing_model.joblib bundle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
import sklearn.compose._column_transformer as _ct

from src.config import MODEL_PATH
from src.model_v3_utils import apply_calibrator_scalar


def _install_sklearn_compat_shim() -> bool:
    """Restore removed internal _RemainderColsList alias for sklearn 1.6.x pickles.

    Models serialized with scikit-learn 1.6.1 store ColumnTransformer remainder
    column indices using `_RemainderColsList`, which was removed in newer
    scikit-learn releases (e.g. 1.10.0). Defining a trivial `list` subclass
    allows unpickling without altering the saved model file or pipeline logic.
    """
    if not hasattr(_ct, "_RemainderColsList"):
        class _RemainderColsList(list):
            pass

        _ct._RemainderColsList = _RemainderColsList
        return True
    return False


@dataclass(frozen=True)
class ModelBundleInfo:
    """Validated metadata extracted from phishing_model.joblib."""

    pipeline: Any
    threshold: float
    features: list[str]
    model_class: str
    classes: list[int]
    n_trees: int | None
    tld_categories_count: int
    tld_target_mean: float | None
    tld_encodings: dict[str, float]
    feature_importances: dict[str, float]
    numeric_features: list[str]
    categorical_features: list[str]
    dropped_fit_features: list[str]
    sklearn_version: str
    compat_shim_applied: bool
    model_path: str
    model_size_bytes: int
    version: str = "v1"
    variant_name: str | None = None
    trained_at: str | None = None
    test_metrics: dict[str, Any] | None = None
    external_eval_summary: dict[str, Any] | None = None
    threshold_selection: dict[str, Any] | None = None
    dataset_summary: dict[str, Any] | None = None
    v1_comparison_summary: dict[str, Any] | None = None
    platt_params: dict[str, float] | None = None
    calibrator: dict[str, Any] | None = None


def load_model_bundle(model_path: Path | str = MODEL_PATH) -> ModelBundleInfo:
    """Load and validate the saved joblib dictionary bundle.

    Expects keys: `pipeline`, `threshold`, and `features`.
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found at: {path}")

    compat_shim_applied = _install_sklearn_compat_shim()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        raw = joblib.load(path)

    if not isinstance(raw, dict):
        raise ValueError(
            f"Expected phishing_model.joblib to contain a dict bundle, got {type(raw).__name__}."
        )

    required_keys = {"pipeline", "threshold", "features"}
    missing_keys = required_keys - set(raw.keys())
    if missing_keys:
        raise ValueError(f"Model bundle is missing required keys: {sorted(missing_keys)}")

    pipeline = raw["pipeline"]
    threshold = float(raw["threshold"])
    features = list(raw["features"])

    if not hasattr(pipeline, "predict_proba"):
        raise ValueError("Saved pipeline does not expose predict_proba().")
    if len(features) == 0:
        raise ValueError("Saved feature list is empty.")

    prep = pipeline.named_steps.get("prep")
    estimator = pipeline.named_steps.get("model")

    numeric_features: list[str] = []
    categorical_features: list[str] = []
    tld_encodings: dict[str, float] = {}
    tld_target_mean: float | None = None
    tld_categories_count = 0
    dropped_fit_features: list[str] = []

    if prep is not None:
        if hasattr(prep, "feature_names_in_"):
            fit_names = list(prep.feature_names_in_)
            dropped_fit_features = [c for c in fit_names if c not in features]
        for name, transformer, cols in getattr(prep, "transformers_", []):
            if name == "num":
                numeric_features = list(cols)
            elif name == "tld":
                categorical_features = list(cols)
                if hasattr(transformer, "categories_") and hasattr(transformer, "encodings_"):
                    cats = list(transformer.categories_[0])
                    encs = np.asarray(transformer.encodings_[0]).tolist()
                    tld_categories_count = len(cats)
                    tld_encodings = {str(c): float(v) for c, v in zip(cats, encs)}
                if hasattr(transformer, "target_mean_"):
                    tld_target_mean = float(transformer.target_mean_)

    classes = [int(c) for c in getattr(estimator, "classes_", [0, 1])]
    n_trees: int | None = None
    feature_importances: dict[str, float] = {}

    if estimator is not None and hasattr(estimator, "booster_"):
        booster = estimator.booster_
        n_trees = int(booster.num_trees())
        gains = booster.feature_importance(importance_type="gain")
        out_names = (
            list(prep.get_feature_names_out())
            if prep is not None and hasattr(prep, "get_feature_names_out")
            else features
        )
        if len(out_names) == len(gains):
            feature_importances = {
                str(fname): float(g) for fname, g in zip(out_names, gains)
            }

    if type(pipeline).__name__ == "SoftVoteBinaryEnsemble":
        model_class_label = "SoftVoteEnsemble"
    elif estimator is not None:
        model_class_label = type(estimator).__name__
    else:
        model_class_label = type(pipeline).__name__

    return ModelBundleInfo(
        pipeline=pipeline,
        threshold=threshold,
        features=features,
        model_class=model_class_label,
        classes=classes,
        n_trees=n_trees,
        tld_categories_count=tld_categories_count,
        tld_target_mean=tld_target_mean,
        tld_encodings=tld_encodings,
        feature_importances=feature_importances,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        dropped_fit_features=dropped_fit_features,
        sklearn_version=sklearn.__version__,
        compat_shim_applied=compat_shim_applied,
        model_path=str(path),
        model_size_bytes=path.stat().st_size,
        version=str(raw.get("version", "v1")),
        variant_name=raw.get("variant_name"),
        trained_at=raw.get("trained_at"),
        test_metrics=raw.get("test_metrics"),
        external_eval_summary=raw.get("external_eval_summary"),
        threshold_selection=raw.get("threshold_selection"),
        dataset_summary=raw.get("dataset_summary"),
        v1_comparison_summary=raw.get("v1_comparison_summary"),
        platt_params=raw.get("platt_params"),
        calibrator=raw.get("calibrator"),
    )


def build_feature_frame(
    extracted_features: dict[str, Any],
    bundle: ModelBundleInfo,
) -> pd.DataFrame:
    """Create a single-row DataFrame matching exact feature names, order, and dtypes.

    Missing numeric values remain `np.nan` — never replaced with fabricated defaults.
    """
    missing_keys = [f for f in bundle.features if f not in extracted_features]
    if missing_keys:
        raise KeyError(
            f"Extracted features dict is missing required model keys: {missing_keys}"
        )

    row: dict[str, Any] = {}
    cat_set = set(bundle.categorical_features or ["TLD"])

    for feat in bundle.features:
        val = extracted_features[feat]
        if feat in cat_set:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                row[feat] = ""
            else:
                row[feat] = str(val).strip().lower().lstrip(".")
        else:
            if val is None:
                row[feat] = np.nan
            else:
                row[feat] = float(val)

    return pd.DataFrame([row], columns=bundle.features)


def apply_platt_calibration(raw_prob: float, platt_params: dict[str, float] | None) -> float:
    """Apply saved Platt sigmoid calibration (`sigmoid(a * logit(p) + b)`) if present."""
    if not platt_params:
        return float(raw_prob)
    import math

    eps = float(platt_params.get("eps", 1e-6))
    p = min(max(float(raw_prob), eps), 1.0 - eps)
    logit = math.log(p / (1.0 - p))
    z = float(platt_params["coef"]) * logit + float(platt_params["intercept"])
    z = min(max(z, -40.0), 40.0)
    return 1.0 / (1.0 + math.exp(-z))


def predict_from_features(
    extracted_features: dict[str, Any],
    bundle: ModelBundleInfo,
) -> tuple[float, float, int, pd.DataFrame]:
    """Run the saved pipeline (plus optional Platt calibration) on extracted features.

    Returns:
        (phishing_probability, legitimate_probability, predicted_class, feature_df)
    """
    df = build_feature_frame(extracted_features, bundle)
    proba = bundle.pipeline.predict_proba(df)[0]

    # Confirmed from TargetEncoder encodings & PhiUSIIL class flip:
    # class 0 = Legitimate, class 1 = Phishing
    legit_idx = bundle.classes.index(0) if 0 in bundle.classes else 0
    phish_idx = bundle.classes.index(1) if 1 in bundle.classes else 1

    raw_phish_prob = float(proba[phish_idx])
    if bundle.calibrator:
        phish_prob = apply_calibrator_scalar(raw_phish_prob, bundle.calibrator)
        legit_prob = 1.0 - phish_prob
    elif bundle.platt_params:
        phish_prob = apply_platt_calibration(raw_phish_prob, bundle.platt_params)
        legit_prob = 1.0 - phish_prob
    else:
        phish_prob = raw_phish_prob
        legit_prob = float(proba[legit_idx])

    predicted_class = 1 if phish_prob >= bundle.threshold else 0

    return phish_prob, legit_prob, predicted_class, df


def compute_feature_contributions(
    feature_df: pd.DataFrame,
    bundle: ModelBundleInfo,
) -> tuple[list[tuple[str, float, Any]], float] | None:
    """Compute exact per-prediction LightGBM TreeSHAP contributions (log-odds).

    Returns:
        (list of (feature_name, contribution_logit, raw_value) sorted by |contribution| desc,
         base_logit) or None if the underlying estimator doesn't support pred_contrib.
    """
    prep = bundle.pipeline.named_steps.get("prep")
    estimator = bundle.pipeline.named_steps.get("model")
    if prep is None or estimator is None or not hasattr(estimator, "booster_"):
        return None

    transformed = prep.transform(feature_df)
    contrib = estimator.booster_.predict(transformed, pred_contrib=True)[0]
    base_logit = float(contrib[-1])
    values = contrib[:-1]

    names = (
        list(prep.get_feature_names_out())
        if hasattr(prep, "get_feature_names_out")
        else list(bundle.features)
    )
    items: list[tuple[str, float, Any]] = []
    for name, c_val in zip(names, values):
        raw_val = feature_df.iloc[0][name] if name in feature_df.columns else None
        items.append((str(name), float(c_val), raw_val))

    items.sort(key=lambda t: abs(t[1]), reverse=True)
    return items, base_logit


def compute_ensemble_breakdown(
    feature_df: pd.DataFrame,
    bundle: ModelBundleInfo,
    *,
    ensemble_prob: float,
    predicted_class: int,
) -> dict[str, Any] | None:
    """Inspect individual sub-model probabilities for SoftVoteBinaryEnsemble bundles.

    Read-only diagnostic helper: never alters predictions, probabilities, or thresholds.
    Returns None for single-estimator bundles (e.g., V1, V2, V2.1).
    """
    if not (hasattr(bundle.pipeline, "pipelines") and hasattr(bundle.pipeline, "weights")):
        return None

    members: list[dict[str, Any]] = []
    explained_name: str | None = None
    explained_raw_prob: float | None = None

    for (name, sub_pipe), weight in zip(bundle.pipeline.pipelines, bundle.pipeline.weights):
        raw_p = float(sub_pipe.predict_proba(feature_df)[0, 1])
        members.append({
            "name": str(name),
            "weight": float(weight),
            "raw_prob": raw_p,
            "raw_class": 1 if raw_p >= 0.5 else 0,
        })
        if explained_name is None and hasattr(sub_pipe, "named_steps"):
            model_obj = sub_pipe.named_steps.get("model")
            if model_obj is not None and hasattr(model_obj, "booster_"):
                explained_name = str(name)
                explained_raw_prob = raw_p

    if explained_name is None or explained_raw_prob is None:
        return None

    ensemble_raw_prob = float(bundle.pipeline.predict_proba(feature_df)[0, 1])
    explained_cal_prob = (
        apply_calibrator_scalar(explained_raw_prob, bundle.calibrator)
        if bundle.calibrator
        else explained_raw_prob
    )
    explained_raw_class = 1 if explained_raw_prob >= 0.5 else 0
    explained_cal_class = 1 if explained_cal_prob >= bundle.threshold else 0
    members_disagree = len({m["raw_class"] for m in members}) > 1

    return {
        "members": members,
        "ensemble_raw_prob": ensemble_raw_prob,
        "ensemble_calibrated_prob": float(ensemble_prob),
        "ensemble_class": int(predicted_class),
        "ensemble_verdict": "Phishing" if predicted_class == 1 else "Legitimate",
        "explained_member": explained_name,
        "explained_raw_prob": explained_raw_prob,
        "explained_raw_class": explained_raw_class,
        "explained_cal_prob": float(explained_cal_prob),
        "explained_cal_class": explained_cal_class,
        "treeshap_diverges": bool(explained_raw_class != predicted_class),
        "treeshap_cal_diverges": bool(explained_cal_class != predicted_class),
        "members_disagree": bool(members_disagree),
        "threshold": float(bundle.threshold),
    }


def get_tld_risk_encoding(tld: str | None, bundle: ModelBundleInfo) -> tuple[float | None, bool]:
    """Return the saved TargetEncoder phishing rate for a TLD and whether it was seen in training."""
    if not tld:
        return bundle.tld_target_mean, False
    norm = str(tld).strip().lower().lstrip(".")
    if norm in bundle.tld_encodings:
        return bundle.tld_encodings[norm], True
    return bundle.tld_target_mean, False
