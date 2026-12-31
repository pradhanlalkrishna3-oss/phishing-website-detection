"""Unit and integration tests for model loading, risk scoring, and history store."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.config import MODEL_PATH
from src.history_store import HistoryStore
from src.model_loader import (
    build_feature_frame,
    compute_feature_contributions,
    get_tld_risk_encoding,
    load_model_bundle,
    predict_from_features,
)
from src.risk_assessment import (
    assess_risk,
    compute_calibrated_risk_score,
    score_to_risk_level,
)


@pytest.fixture(scope="module")
def bundle():
    return load_model_bundle(MODEL_PATH)


def _make_legit_vector(features: list[str]) -> dict:
    vec = {f: 0.0 for f in features}
    vec.update({
        "URLLength": 23,
        "DomainLength": 15,
        "IsDomainIP": 0,
        "CharContinuationRate": 1.0,
        "TLDLength": 3,
        "NoOfSubDomain": 1,
        "HasObfuscation": 0,
        "NoOfObfuscatedChar": 0,
        "ObfuscationRatio": 0.0,
        "NoOfLettersInURL": 10,
        "LetterRatioInURL": 10 / 23,
        "NoOfDegitsInURL": 0,
        "DegitRatioInURL": 0.0,
        "NoOfEqualsInURL": 0,
        "NoOfQMarkInURL": 0,
        "NoOfAmpersandInURL": 0,
        "NoOfOtherSpecialCharsInURL": 1,
        "SpacialCharRatioInURL": 1 / 23,
        "IsHTTPS": 1,
        "PathLength": 0,
        "PathDepth": 0,
        "DomainHyphens": 0,
        "DomainDigits": 0,
        "DomainEntropy": 2.9,
        "HasSensitiveWord": 0,
        "LineOfCode": 1400,
        "LargestLineLength": 4500,
        "HasTitle": 1,
        "DomainTitleMatchScore": 100.0,
        "URLTitleMatchScore": 100.0,
        "HasFavicon": 1,
        "Robots": 1,
        "IsResponsive": 1,
        "NoOfURLRedirect": 0,
        "NoOfSelfRedirect": 0,
        "HasDescription": 1,
        "NoOfPopup": 0,
        "NoOfiFrame": 0,
        "HasExternalFormSubmit": 0,
        "HasSocialNet": 1,
        "HasSubmitButton": 1,
        "HasHiddenFields": 1,
        "HasPasswordField": 0,
        "Bank": 0,
        "Pay": 0,
        "Crypto": 0,
        "HasCopyrightInfo": 1,
        "NoOfImage": 35,
        "NoOfCSS": 5,
        "NoOfJS": 15,
        "NoOfSelfRef": 90,
        "NoOfEmptyRef": 0,
        "NoOfExternalRef": 40,
        "TotalRefs": 130,
        "ExternalRefRatio": 40 / 131,
        "EmptyRefRatio": 0.0,
        "ResourceCount": 55,
        "TrustSignals": 6,
        "PasswordNoCopyright": 0,
        "TLD": "com",
    })
    return vec


def _make_phish_vector(features: list[str]) -> dict:
    vec = {f: 0.0 for f in features}
    vec.update({
        "URLLength": 68,
        "DomainLength": 30,
        "IsDomainIP": 0,
        "CharContinuationRate": 0.62,
        "TLDLength": 3,
        "NoOfSubDomain": 2,
        "HasObfuscation": 0,
        "NoOfObfuscatedChar": 0,
        "ObfuscationRatio": 0.0,
        "NoOfLettersInURL": 46,
        "LetterRatioInURL": 46 / 68,
        "NoOfDegitsInURL": 4,
        "DegitRatioInURL": 4 / 68,
        "NoOfEqualsInURL": 1,
        "NoOfQMarkInURL": 1,
        "NoOfAmpersandInURL": 0,
        "NoOfOtherSpecialCharsInURL": 6,
        "SpacialCharRatioInURL": 6 / 68,
        "IsHTTPS": 0,
        "PathLength": 30,
        "PathDepth": 3,
        "DomainHyphens": 2,
        "DomainDigits": 2,
        "DomainEntropy": 3.9,
        "HasSensitiveWord": 1,
        "LineOfCode": 42,
        "LargestLineLength": 180,
        "HasTitle": 1,
        "DomainTitleMatchScore": 0.0,
        "URLTitleMatchScore": 0.0,
        "HasFavicon": 0,
        "Robots": 0,
        "IsResponsive": 0,
        "NoOfURLRedirect": 0,
        "NoOfSelfRedirect": 0,
        "HasDescription": 0,
        "NoOfPopup": 1,
        "NoOfiFrame": 0,
        "HasExternalFormSubmit": 1,
        "HasSocialNet": 0,
        "HasSubmitButton": 1,
        "HasHiddenFields": 1,
        "HasPasswordField": 1,
        "Bank": 1,
        "Pay": 1,
        "Crypto": 0,
        "HasCopyrightInfo": 0,
        "NoOfImage": 1,
        "NoOfCSS": 0,
        "NoOfJS": 0,
        "NoOfSelfRef": 1,
        "NoOfEmptyRef": 3,
        "NoOfExternalRef": 0,
        "TotalRefs": 1,
        "ExternalRefRatio": 0.0,
        "EmptyRefRatio": 3 / 5,
        "ResourceCount": 1,
        "TrustSignals": 0,
        "PasswordNoCopyright": 1,
        "TLD": "xyz",
    })
    return vec


def test_model_bundle_contract(bundle):
    assert bundle.model_class == "LGBMClassifier"
    assert bundle.classes == [0, 1]
    assert len(bundle.features) == 60
    assert bundle.features[-1] == "TLD"
    assert "NoOfDegitsInURL" in bundle.features
    assert "SpacialCharRatioInURL" in bundle.features
    assert "NoOfiFrame" in bundle.features
    assert math.isclose(bundle.threshold, 2.149824953952052e-05, rel_tol=1e-12)
    assert bundle.n_trees == 300
    assert bundle.tld_categories_count == 657
    assert set(bundle.dropped_fit_features) == {
        "URLSimilarityIndex",
        "TLDLegitimateProb",
        "URLCharProb",
    }


def test_build_feature_frame_preserves_order_and_nans(bundle):
    vec = _make_legit_vector(bundle.features)
    vec["LineOfCode"] = None
    vec["TLD"] = "  .COM  "
    df = build_feature_frame(vec, bundle)
    assert list(df.columns) == bundle.features
    assert df.loc[0, "TLD"] == "com"
    assert np.isnan(df.loc[0, "LineOfCode"])

    # Missing key must raise
    bad = dict(vec)
    bad.pop("URLLength")
    with pytest.raises(KeyError):
        build_feature_frame(bad, bundle)


def test_predictions_and_tld_lookup(bundle):
    legit_vec = _make_legit_vector(bundle.features)
    p_phish, p_legit, cls, df_legit = predict_from_features(legit_vec, bundle)
    assert cls == 0
    assert p_phish < bundle.threshold
    assert math.isclose(p_phish + p_legit, 1.0, abs_tol=1e-9)

    contrib_res = compute_feature_contributions(df_legit, bundle)
    assert contrib_res is not None
    contribs, base_logit = contrib_res
    assert len(contribs) == 60
    reconstructed_logit = base_logit + sum(c for _, c, _ in contribs)
    reconstructed_prob = 1.0 / (1.0 + math.exp(-reconstructed_logit))
    assert math.isclose(reconstructed_prob, p_phish, abs_tol=1e-6)

    phish_vec = _make_phish_vector(bundle.features)
    p_phish2, p_legit2, cls2, _ = predict_from_features(phish_vec, bundle)
    assert cls2 == 1
    assert p_phish2 >= bundle.threshold
    assert math.isclose(p_phish2 + p_legit2, 1.0, abs_tol=1e-9)

    # Partial vector with NaNs must still run without fabricating values
    partial_vec = dict(legit_vec)
    partial_vec["LineOfCode"] = None
    partial_vec["TotalRefs"] = None
    p_partial, _, _, df_partial = predict_from_features(partial_vec, bundle)
    assert 0.0 <= p_partial <= 1.0
    assert np.isnan(df_partial.loc[0, "LineOfCode"])
    assert np.isnan(df_partial.loc[0, "TotalRefs"])

    gov_enc, gov_known = get_tld_risk_encoding("GOV", bundle)
    assert gov_known is True
    assert gov_enc == 0.0
    unk_enc, unk_known = get_tld_risk_encoding("definitelyunknowntld999", bundle)
    assert unk_known is False
    assert math.isclose(unk_enc, bundle.tld_target_mean, rel_tol=1e-9)


def test_risk_score_calibration_and_bands(bundle):
    thr = bundle.threshold
    probs = [0.0, 1e-12, 1e-10, 1e-8, 1e-6, thr * 0.99, thr, 1e-4, 1e-3, 0.05, 0.5, 0.99, 1.0]
    scores = [compute_calibrated_risk_score(p, thr) for p in probs]
    assert scores == sorted(scores)
    assert scores[0] == 0.0
    assert scores[-1] == 100.0
    assert compute_calibrated_risk_score(thr * 0.99, thr) < 50.0
    assert compute_calibrated_risk_score(thr, thr) == 50.0
    assert compute_calibrated_risk_score(0.95, thr) >= 85.0

    assert score_to_risk_level(10)[0] == "Low"
    assert score_to_risk_level(40)[0] == "Guarded"
    assert score_to_risk_level(55)[0] == "Medium"
    assert score_to_risk_level(75)[0] == "High"
    assert score_to_risk_level(92)[0] == "Critical"

    # Partial scan note check
    assessment = assess_risk(
        0.001, 0.999, 1, _make_phish_vector(bundle.features), bundle, missing_features=["Robots"]
    )
    assert assessment.is_partial_scan is True
    assert assessment.extracted_count == 59
    assert "not fabricated" in assessment.confidence_note


def test_history_store_crud(tmp_path: Path):
    db = tmp_path / "test_history.db"
    store = HistoryStore(db)
    assert store.get_summary_stats()["total"] == 0

    id1 = store.add_scan(
        url="https://www.example.com",
        final_url="https://www.example.com",
        verdict="Legitimate",
        risk_score=12.4,
        risk_level="Low",
        phishing_probability=1e-10,
        legitimate_probability=1.0 - 1e-10,
        threshold=2.149824953952052e-05,
        fetch_status="ok",
        http_status=200,
        extracted_count=60,
        total_features=60,
        scan_duration_ms=420,
        error_message=None,
        features={"URLLength": 23, "LineOfCode": float("nan")},
    )
    id2 = store.add_scan(
        url="http://192.0.2.10/login",
        final_url=None,
        verdict="Phishing",
        risk_score=91.2,
        risk_level="Critical",
        phishing_probability=0.88,
        legitimate_probability=0.12,
        threshold=2.149824953952052e-05,
        fetch_status="timeout",
        http_status=None,
        extracted_count=26,
        total_features=60,
        scan_duration_ms=5012,
        error_message="Timed out",
        features={"URLLength": 23, "LineOfCode": None},
    )

    stats = store.get_summary_stats()
    assert stats["total"] == 2
    assert stats["legitimate"] == 1
    assert stats["phishing"] == 1

    all_rows = store.get_scans()
    assert [r["id"] for r in all_rows] == [id2, id1]
    assert all_rows[1]["features"]["LineOfCode"] is None  # NaN sanitized cleanly

    assert len(store.get_scans(verdict_filter="Phishing")) == 1
    assert len(store.get_scans(search_query="example.com")) == 1

    csv_df = store.export_dataframe()
    assert len(csv_df) == 2
    assert "features_json" not in csv_df.columns

    store.delete_scan(id1)
    assert store.get_summary_stats()["total"] == 1

    store.clear_all()
    assert store.get_summary_stats()["total"] == 0
