"""Tests for domain-agnostic HasSensitiveWord detection and shift-bias alerts."""

from __future__ import annotations

from src.config import MODEL_PATH
from src.feature_extractor import extract_url_features
from src.model_loader import load_model_bundle
from src.risk_assessment import assess_risk


def test_brand_word_not_flagged_on_own_domain():
    assert extract_url_features("https://www.google.com")["HasSensitiveWord"] == 0
    assert extract_url_features("https://www.paypal.com")["HasSensitiveWord"] == 0
    assert extract_url_features("https://github.com")["HasSensitiveWord"] == 0

    # Still flagged on lookalike domains, subdomains, paths, or lure keywords
    assert extract_url_features("https://google-verify.xyz")["HasSensitiveWord"] == 1
    assert extract_url_features("https://paypal.evil.xyz")["HasSensitiveWord"] == 1
    assert extract_url_features("https://evil.com/google/home")["HasSensitiveWord"] == 1
    assert extract_url_features("https://www.google.com/login")["HasSensitiveWord"] == 1
    assert extract_url_features("https://www.g00gle-signin.com")["HasSensitiveWord"] == 1


def test_dataset_shift_warning_only_for_format_driven_phish_verdicts():
    bundle = load_model_bundle(MODEL_PATH)
    clean_feats = {f: 0 for f in bundle.features}
    clean_feats.update({
        "IsHTTPS": 1,
        "IsDomainIP": 0,
        "HasObfuscation": 0,
        "HasSensitiveWord": 0,
        "HasExternalFormSubmit": 0,
        "PasswordNoCopyright": 0,
        "TotalRefs": 50,
        "TLD": "com",
    })
    shift_contribs = [
        ("LineOfCode", 16.5, 51),
        ("LargestLineLength", 7.6, 76737),
        ("HasSocialNet", 1.1, 0),
        ("TotalRefs", -2.2, 50),
    ]
    ar_shift = assess_risk(0.99999, 1e-5, 1, clean_feats, bundle, local_contribs=shift_contribs)
    assert ar_shift.verdict == "Phishing"  # raw model verdict preserved!
    assert ar_shift.dataset_shift_warning is not None
    assert "distribution shift" in ar_shift.dataset_shift_warning

    # Must NOT raise shift warning when an actual phishing signal exists
    phish_feats = dict(clean_feats)
    phish_feats["HasExternalFormSubmit"] = 1
    ar_real = assess_risk(0.99999, 1e-5, 1, phish_feats, bundle, local_contribs=shift_contribs)
    assert ar_real.dataset_shift_warning is None
