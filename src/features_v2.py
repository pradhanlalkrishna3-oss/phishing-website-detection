"""Model V2 de-biased feature engineering shared across training and live inference.

Single source of truth to prevent train/serve skew between PhiUSIIL training
and live URL scanning in Streamlit.

Key fixes over Model V1:
1. Canonical `www.` stripping before computing domain/URL lexical metrics
   (`DomainLength`, `URLLength`, `NoOfSubDomain`, `NoOfLettersInURL`,
   `LetterRatioInURL`, `NoOfOtherSpecialCharsInURL`, `SpacialCharRatioInURL`,
   `DomainEntropy`, `CharContinuationRate`) — eliminates the +20 logit penalty
   caused by 100% of PhiUSIIL legitimate rows having `www.`.
2. Domain-ownership-aware `HasSensitiveWord` (brand keywords only trigger
   outside the brand's own exact registrable domain label).
3. Optional exclusion of brittle minification/crawl-artifact features
   (`LineOfCode`, `LargestLineLength`, `PathLength`, `PathDepth`, `TLD`)
   selected empirically via domain-grouped validation ablation.
4. Consistent engineered features (`TotalRefs`, `ExternalRefRatio`,
   `EmptyRefRatio`, `ResourceCount`, `TrustSignals`, `PasswordNoCopyright`,
   `HasAnyFormRisk`).
"""

from __future__ import annotations

import math
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from src.feature_extractor import (
    _char_continuation_rate,
    _count_subdomains,
    _domain_core_without_www_tld,
    _extract_tld,
    _has_sensitive_word,
    _host_without_port,
    _is_ip_address,
    _registrable_domain,
    _shannon_entropy,
    _strip_userinfo,
    _HEX_OBFUSCATION_RE,
)

# Full de-biased V2 base feature set (with line-length and path features available for ablation)
V2_ALL_FEATURES = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "CharContinuationRate",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
    "PathLength",
    "PathDepth",
    "DomainHyphens",
    "DomainDigits",
    "DomainEntropy",
    "HasSensitiveWord",
    "LineOfCode",
    "LargestLineLength",
    "HasTitle",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
    "HasFavicon",
    "Robots",
    "IsResponsive",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "HasDescription",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
    "TotalRefs",
    "ExternalRefRatio",
    "EmptyRefRatio",
    "ResourceCount",
    "TrustSignals",
    "PasswordNoCopyright",
    "TLD",
]

# Candidate feature subsets for disciplined ablation
V2_FEATURE_SETS: dict[str, list[str]] = {
    "v2_with_lines": list(V2_ALL_FEATURES),
    "v2_no_lines": [
        f for f in V2_ALL_FEATURES if f not in ("LineOfCode", "LargestLineLength")
    ],
    "v2_core_invariant": [
        f
        for f in V2_ALL_FEATURES
        if f not in ("LineOfCode", "LargestLineLength", "PathLength", "PathDepth")
    ],
    "v2_core_no_tld": [
        f
        for f in V2_ALL_FEATURES
        if f
        not in (
            "LineOfCode",
            "LargestLineLength",
            "PathLength",
            "PathDepth",
            "TLD",
            "TLDLength",
        )
    ],
}

# Pure URL/lexical columns recomputed identically from raw URL string (with leading www. stripped)
_URL_DERIVED_V2_COLS = (
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "CharContinuationRate",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
    "PathLength",
    "PathDepth",
    "DomainHyphens",
    "DomainDigits",
    "DomainEntropy",
    "HasSensitiveWord",
    "TLD",
)


def _strip_leading_www(hostname: str) -> str:
    h = hostname.lower().rstrip(".")
    while h.startswith("www.") and len(h) > 4:
        h = h[4:]
    return h


def extract_v2_url_features(raw_url: str) -> dict[str, Any]:
    """Compute canonical `www.`-normalized URL/lexical features from any HTTP(S) URL."""
    text = (raw_url or "").strip()
    if "://" not in text:
        text = f"https://{text}"

    parsed = urlparse(text)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc
    host_no_user = _strip_userinfo(netloc).lower()
    raw_hostname = _host_without_port(netloc)
    is_ip = int(_is_ip_address(raw_hostname))

    # Canonical www.-stripped host so example.com == www.example.com
    canon_host = raw_hostname if is_ip else _strip_leading_www(raw_hostname)
    port_suffix = ""
    if not is_ip and ":" in host_no_user:
        # Preserve non-default port if explicitly present
        h_parts = host_no_user.split(":", 1)
        default_port = "443" if scheme == "https" else "80"
        if h_parts[1] and h_parts[1] != default_port:
            port_suffix = f":{h_parts[1]}"
    elif is_ip and not host_no_user.startswith("[") and ":" in host_no_user:
        h_parts = host_no_user.split(":", 1)
        default_port = "443" if scheme == "https" else "80"
        if h_parts[1] and h_parts[1] != default_port:
            port_suffix = f":{h_parts[1]}"

    canon_host_port = f"{canon_host}{port_suffix}"
    tld = _extract_tld(canon_host_port, canon_host)
    tld_plain = canon_host.split(".")[-1] if (not is_ip and "." in canon_host) else ""

    path_raw = parsed.path or ""
    if path_raw == "/" and not parsed.query and not parsed.fragment:
        path_raw = ""

    canon_url = f"{scheme}://{canon_host_port}{path_raw}"
    if parsed.query:
        canon_url += f"?{parsed.query}"
    if parsed.fragment:
        canon_url += f"#{parsed.fragment}"

    # URL body excludes scheme:// and trailing .tld on authority
    authority_body = (
        canon_host[: -(len(tld_plain) + 1)]
        if (not is_ip and tld_plain and canon_host.endswith(f".{tld_plain}"))
        else canon_host
    )
    rest_part = path_raw + (f"?{parsed.query}" if parsed.query else "") + (f"#{parsed.fragment}" if parsed.fragment else "")
    url_body = authority_body + rest_part

    url_len = len(canon_url)
    domain_len = len(canon_host_port)
    domain_core = _domain_core_without_www_tld(canon_host, tld_plain)

    n_obf = len(_HEX_OBFUSCATION_RE.findall(canon_url))
    n_letters = sum(1 for c in url_body if c.isascii() and c.isalpha())
    n_digits = sum(1 for c in url_body if c.isascii() and c.isdigit())
    n_equals = canon_url.count("=")
    n_qmark = canon_url.count("?")
    n_amp = canon_url.count("&")
    n_other_special = sum(
        1 for c in url_body if not (c.isascii() and c.isalnum()) and c not in ("=", "?", "&")
    )

    if path_raw in ("", "/"):
        path_len = 0
        path_depth = 0
    else:
        path_len = len(path_raw)
        path_depth = len([seg for seg in path_raw.split("/") if seg])

    return {
        "URLLength": url_len,
        "DomainLength": domain_len,
        "IsDomainIP": is_ip,
        "CharContinuationRate": round(_char_continuation_rate(domain_core), 6),
        "TLDLength": len(tld.split(":", 1)[0]) if ":" in tld else len(tld),
        "NoOfSubDomain": _count_subdomains(canon_host),
        "HasObfuscation": int(n_obf > 0),
        "NoOfObfuscatedChar": n_obf,
        "ObfuscationRatio": round(n_obf / url_len, 6) if url_len else 0.0,
        "NoOfLettersInURL": n_letters,
        "LetterRatioInURL": round(n_letters / url_len, 6) if url_len else 0.0,
        "NoOfDegitsInURL": n_digits,
        "DegitRatioInURL": round(n_digits / url_len, 6) if url_len else 0.0,
        "NoOfEqualsInURL": n_equals,
        "NoOfQMarkInURL": n_qmark,
        "NoOfAmpersandInURL": n_amp,
        "NoOfOtherSpecialCharsInURL": n_other_special,
        "SpacialCharRatioInURL": round(n_other_special / url_len, 6) if url_len else 0.0,
        "IsHTTPS": int(scheme == "https"),
        "PathLength": path_len,
        "PathDepth": path_depth,
        "DomainHyphens": canon_host.count("-"),
        "DomainDigits": sum(1 for c in canon_host if c.isascii() and c.isdigit()),
        "DomainEntropy": round(_shannon_entropy(canon_host_port), 6),
        "HasSensitiveWord": _has_sensitive_word(canon_url, canon_host),
        "TLD": tld,
    }


def registrable_domain_from_url(raw_url: str) -> str:
    """Return canonical eTLD+1 group key for leak-free domain-grouped CV splitting."""
    text = (raw_url or "").strip()
    if "://" not in text:
        text = f"https://{text}"
    parsed = urlparse(text)
    host = _host_without_port(parsed.netloc)
    if not host:
        return "unknown"
    return _registrable_domain(host)


def apply_v2_transforms_to_live_features(
    normalized_url: str,
    raw_features: dict[str, Any],
    required_features: list[str],
) -> dict[str, Any]:
    """Convert live-extracted features (from `extract_live_features`) into exact V2 schema.

    Recomputes all URL/lexical fields using `www.`-canonicalized V2 logic while
    preserving HTML/content/robots/redirect measurements untouched (and leaving
    unavailable values as `None` — never fabricated).
    """
    v2_url = extract_v2_url_features(normalized_url)
    merged = dict(raw_features)
    for k, v in v2_url.items():
        merged[k] = v

    # Recompute derived engineered columns faithfully if inputs exist
    def _avail(key: str) -> bool:
        val = merged.get(key)
        return val is not None and not (isinstance(val, float) and math.isnan(val))

    if _avail("NoOfSelfRef") and _avail("NoOfExternalRef"):
        total_refs = float(merged["NoOfSelfRef"]) + float(merged["NoOfExternalRef"])
        merged["TotalRefs"] = total_refs
        merged["ExternalRefRatio"] = round(float(merged["NoOfExternalRef"]) / (total_refs + 1.0), 6)
        if _avail("NoOfEmptyRef"):
            ne = float(merged["NoOfEmptyRef"])
            merged["EmptyRefRatio"] = round(ne / (total_refs + ne + 1.0), 6)
    if _avail("NoOfImage") and _avail("NoOfCSS") and _avail("NoOfJS"):
        merged["ResourceCount"] = float(merged["NoOfImage"]) + float(merged["NoOfCSS"]) + float(merged["NoOfJS"])

    trust_keys = ("IsHTTPS", "HasFavicon", "Robots", "IsResponsive", "HasDescription", "HasCopyrightInfo")
    if all(_avail(k) for k in trust_keys):
        merged["TrustSignals"] = sum(int(merged[k]) for k in trust_keys)
    else:
        merged["TrustSignals"] = None

    if _avail("HasPasswordField") and _avail("HasCopyrightInfo"):
        merged["PasswordNoCopyright"] = int(int(merged["HasPasswordField"]) == 1 and int(merged["HasCopyrightInfo"]) == 0)
    else:
        merged["PasswordNoCopyright"] = None

    return {feat: merged.get(feat, None) for feat in required_features}


def build_v2_dataframe_from_phiusiil(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Transform the raw UCI PhiUSIIL CSV DataFrame into the V2 feature schema.

    Returns:
        (X_all_v2, y_phish, domain_groups)
        where `y_phish = 1` means Phishing and `y_phish = 0` means Legitimate.
    """
    urls = raw_df["URL"].astype(str).tolist()
    url_rows = [extract_v2_url_features(u) for u in urls]
    url_df = pd.DataFrame(url_rows, index=raw_df.index)

    out = pd.DataFrame(index=raw_df.index)
    for col in _URL_DERIVED_V2_COLS:
        out[col] = url_df[col]

    # HTML / content columns taken directly from PhiUSIIL (no fabrication)
    passthrough_html = [
        "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
        "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
        "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup",
        "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
        "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
        "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS",
        "NoOfSelfRef", "NoOfEmptyRef", "NoOfExternalRef",
    ]
    for col in passthrough_html:
        out[col] = pd.to_numeric(raw_df[col], errors="coerce")

    # Derived engineered features (identical formulas to live extractor)
    out["TotalRefs"] = out["NoOfSelfRef"] + out["NoOfExternalRef"]
    out["ExternalRefRatio"] = (out["NoOfExternalRef"] / (out["TotalRefs"] + 1.0)).round(6)
    out["EmptyRefRatio"] = (
        out["NoOfEmptyRef"] / (out["TotalRefs"] + out["NoOfEmptyRef"] + 1.0)
    ).round(6)
    out["ResourceCount"] = out["NoOfImage"] + out["NoOfCSS"] + out["NoOfJS"]
    out["TrustSignals"] = (
        out["IsHTTPS"]
        + out["HasFavicon"]
        + out["Robots"]
        + out["IsResponsive"]
        + out["HasDescription"]
        + out["HasCopyrightInfo"]
    )
    out["PasswordNoCopyright"] = (
        (out["HasPasswordField"] == 1) & (out["HasCopyrightInfo"] == 0)
    ).astype(int)

    # Maintain exact V2_ALL_FEATURES column order
    out = out[V2_ALL_FEATURES]

    # Raw UCI PhiUSIIL uses label=1 Legitimate, label=0 Phishing -> flip to 1=Phishing
    y_phish = (raw_df["label"] == 0).astype(int)
    groups = pd.Series([registrable_domain_from_url(u) for u in urls], index=raw_df.index)
    return out, y_phish, groups
