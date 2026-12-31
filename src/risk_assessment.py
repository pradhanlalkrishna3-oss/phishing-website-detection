"""Threshold-calibrated risk scoring and human-readable risk factor analysis."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from src.config import RISK_LEVELS
from src.model_loader import ModelBundleInfo, get_tld_risk_encoding


# Critical features required before running binary phishing classification
CRITICAL_ASSESSMENT_FEATURES = (
    "TotalRefs",
    "NoOfSelfRef",
    "NoOfExternalRef",
    "ResourceCount",
    "HasTitle",
    "HasSocialNet",
    "HasDescription",
    "HasCopyrightInfo",
    "HasFavicon",
    "IsResponsive",
    "HasPasswordField",
    "HasExternalFormSubmit",
    "DomainTitleMatchScore",
    "IsHTTPS",
    "TLD",
)
MIN_COMPLETENESS_PCT = 95.0


@dataclass(frozen=True)
class RiskAssessment:
    """Structured 4-outcome prediction and risk evaluation output."""

    verdict: str  # "Legitimate", "Phishing", "Unable to Assess", or "Website Not Found"
    predicted_class: int | None  # 0 = Legitimate, 1 = Phishing, None = inconclusive/not found
    phishing_probability: float | None
    legitimate_probability: float | None
    threshold: float
    risk_score: float | None  # 0.0 to 100.0 (50.0 = threshold); None when Unable to Assess
    risk_level: str  # Low / Guarded / Medium / High / Critical / Inconclusive
    risk_color: str
    confidence_note: str
    is_partial_scan: bool
    extracted_count: int
    total_features: int
    missing_features: list[str]
    risk_factors: list[dict[str, str]]  # {"severity": ..., "title": ..., "detail": ...}
    trust_factors: list[dict[str, str]]
    tld_encoding: float | None
    tld_known: bool
    dataset_shift_warning: str | None = None
    is_assessable: bool = True
    completeness_pct: float = 100.0
    model_confidence: float | None = None
    explanation_summary: str = ""


_LOG10_MIN = -12.0  # floor for log-scale mapping (1e-12)


def compute_calibrated_risk_score(phishing_prob: float, threshold: float) -> float:
    """Map raw phishing probability to a monotonic 0–100 Risk Score anchored at threshold.

    - For well-calibrated thresholds (`threshold >= 0.05`, e.g. Model V2 at 0.30):
      piecewise linear mapping `[0, threshold) -> [0, 49.0]` and
      `[threshold, 1.0] -> [50.0, 100.0]`.
    - For extreme recall-tuned thresholds (`threshold < 0.05`, e.g. Model V1 at 2.15e-5):
      log10-anchored mapping so values above threshold still score >= 50.0.
    """
    p = min(max(float(phishing_prob), 0.0), 1.0)
    t = min(max(float(threshold), 1e-11), 1.0 - 1e-11)

    if t >= 0.05:
        if p < t:
            return round(min(max(49.0 * (p / t), 0.0), 49.0), 1)
        if p >= 1.0:
            return 100.0
        return round(min(max(50.0 + 50.0 * ((p - t) / (1.0 - t)), 50.0), 100.0), 1)

    log_t = math.log10(t)

    if p <= 10.0 ** _LOG10_MIN:
        return 0.0
    if p >= 1.0:
        return 100.0

    log_p = math.log10(p)
    if p < t:
        denom = log_t - _LOG10_MIN
        score = 49.0 * (log_p - _LOG10_MIN) / denom if denom > 0 else 0.0
        return round(min(max(score, 0.0), 49.0), 1)

    denom = 0.0 - log_t
    score = 50.0 + 50.0 * (log_p - log_t) / denom if denom > 0 else 100.0
    return round(min(max(score, 50.0), 100.0), 1)


def score_to_risk_level(score: float) -> tuple[str, str]:
    """Return (level_name, hex_color) for a 0–100 risk score."""
    rounded = int(round(score))
    rounded = min(max(rounded, 0), 100)
    for lo, hi, label, color in RISK_LEVELS:
        if lo <= rounded <= hi:
            return label, color
    return "Critical", "#ef4444"


def _is_available(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, float) and math.isnan(val):
        return False
    return True


def _analyze_signals(
    features: dict[str, Any],
    bundle: ModelBundleInfo,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Generate explainable phishing risk indicators and positive trust indicators."""
    risks: list[dict[str, str]] = []
    trusts: list[dict[str, str]] = []

    def add_risk(severity: str, title: str, detail: str) -> None:
        risks.append({"severity": severity, "title": title, "detail": detail})

    def add_trust(title: str, detail: str) -> None:
        trusts.append({"severity": "positive", "title": title, "detail": detail})

    # Transport security
    if _is_available(features.get("IsHTTPS")):
        if int(features["IsHTTPS"]) == 0:
            add_risk("high", "Unencrypted HTTP Connection", "Site does not use HTTPS transport encryption.")
        else:
            add_trust("HTTPS Enabled", "URL uses encrypted HTTPS scheme.")

    # IP host
    if _is_available(features.get("IsDomainIP")) and int(features["IsDomainIP"]) == 1:
        add_risk("high", "IP Address Used as Host", "Legitimate sites rarely serve users directly from raw IP addresses.")

    # Obfuscation
    if _is_available(features.get("HasObfuscation")) and int(features["HasObfuscation"]) == 1:
        n_obf = int(features.get("NoOfObfuscatedChar", 0))
        add_risk("medium", "URL Percent-Encoding Obfuscation", f"Detected {n_obf} percent-encoded sequence(s) in the URL.")

    # URL structure
    if _is_available(features.get("NoOfSubDomain")):
        ns = int(features["NoOfSubDomain"])
        if ns >= 3:
            add_risk("medium", "Excessive Subdomains", f"URL contains {ns} subdomain levels, a common spoofing pattern.")

    if _is_available(features.get("HasSensitiveWord")) and int(features["HasSensitiveWord"]) == 1:
        add_risk("medium", "Sensitive Keyword in URL", "URL contains authentication, account, or financial lure keywords.")

    if _is_available(features.get("DomainHyphens")) and int(features["DomainHyphens"]) >= 2:
        add_risk("low", "Multiple Hyphens in Domain", f"Hostname contains {int(features['DomainHyphens'])} hyphens.")

    if _is_available(features.get("DomainEntropy")) and float(features["DomainEntropy"]) >= 3.8:
        add_risk(
            "medium",
            "High Domain Entropy",
            f"Hostname Shannon entropy is {float(features['DomainEntropy']):.2f} bits/char (looks potentially randomized).",
        )

    if _is_available(features.get("PathLength")) and int(features["PathLength"]) > 0:
        add_risk(
            "low",
            "Non-Root URL Path",
            f"Deep/non-root path (PathLength={int(features['PathLength'])}, PathDepth={int(features.get('PathDepth', 0))}); note the training dataset heavily consists of root homepages.",
        )

    # TLD target encoding
    tld = features.get("TLD")
    tld_enc, tld_known = get_tld_risk_encoding(tld, bundle)
    if tld_enc is not None:
        if tld_enc >= 0.75:
            add_risk(
                "high",
                f"High-Risk TLD (.{tld})",
                f"Saved TargetEncoder phishing rate for '.{tld}' is {tld_enc:.1%}{' (seen in training)' if tld_known else ' (unseen fallback)'}.",
            )
        elif tld_enc <= 0.15 and tld_known:
            add_trust(
                f"Reputable TLD (.{tld})",
                f"Saved TargetEncoder phishing rate for '.{tld}' is low ({tld_enc:.1%}).",
            )

    # HTML / content signals (only evaluate if fetched!)
    if _is_available(features.get("HasExternalFormSubmit")) and int(features["HasExternalFormSubmit"]) == 1:
        add_risk("high", "External Form Submission", "At least one HTML <form> submits data to a different domain.")

    if _is_available(features.get("PasswordNoCopyright")) and int(features["PasswordNoCopyright"]) == 1:
        add_risk("high", "Password Field Without Copyright", "Login/password input detected with no copyright notice.")

    if _is_available(features.get("HasPasswordField")) and int(features["HasPasswordField"]) == 1:
        if not (_is_available(features.get("PasswordNoCopyright")) and int(features["PasswordNoCopyright"]) == 1):
            add_risk("low", "Password Input Detected", "Page requests credentials via an HTML password field.")

    if _is_available(features.get("TotalRefs")):
        tr = int(features["TotalRefs"])
        if tr <= 7:
            add_risk(
                "high",
                "Very Low Hyperlink Graph (TotalRefs)",
                f"Only {tr} internal/external hyperlinks found (top model split threshold is 7.5).",
            )
        elif tr >= 25:
            add_trust("Rich Hyperlink Structure", f"Page contains {tr} internal and external hyperlinks.")

    if _is_available(features.get("HasSocialNet")):
        if int(features["HasSocialNet"]) == 1:
            add_trust("Social Links Present", "Links to established social platforms were detected.")
        else:
            add_risk("low", "No Social Media Links", "No outbound links to major social platforms were detected.")

    if _is_available(features.get("HasDescription")):
        if int(features["HasDescription"]) == 1:
            add_trust("Meta Description Present", "Page defines a descriptive <meta name='description'> tag.")
        else:
            add_risk("low", "Missing Meta Description", "Page lacks a standard SEO meta description.")

    if _is_available(features.get("HasCopyrightInfo")) and int(features["HasCopyrightInfo"]) == 1:
        add_trust("Copyright Notice Present", "Page includes copyright attribution.")

    if _is_available(features.get("HasFavicon")) and int(features["HasFavicon"]) == 1:
        add_trust("Favicon Declared", "HTML declares a site favicon.")

    if _is_available(features.get("IsResponsive")) and int(features["IsResponsive"]) == 1:
        add_trust("Responsive Viewport", "Page includes a mobile-responsive viewport meta tag.")

    if _is_available(features.get("Robots")) and int(features["Robots"]) == 1:
        add_trust("robots.txt Available", "Site serves a valid, non-empty /robots.txt file.")

    if _is_available(features.get("DomainTitleMatchScore")) and float(features["DomainTitleMatchScore"]) >= 70.0:
        add_trust(
            "Strong Domain–Title Match",
            f"Domain matches page title with score {float(features['DomainTitleMatchScore']):.1f}/100.",
        )

    if _is_available(features.get("NoOfPopup")) and int(features["NoOfPopup"]) >= 3:
        add_risk("medium", "Multiple Popup Scripts", f"Detected {int(features['NoOfPopup'])} popup/dialog JS calls.")

    if _is_available(features.get("NoOfiFrame")) and int(features["NoOfiFrame"]) >= 3:
        add_risk("low", "Multiple Embedded iFrames", f"Page contains {int(features['NoOfiFrame'])} <iframe> elements.")

    if _is_available(features.get("EmptyRefRatio")) and float(features["EmptyRefRatio"]) >= 0.5:
        add_risk(
            "medium",
            "High Empty Link Ratio",
            f"{float(features['EmptyRefRatio']):.0%} of links are empty or '#' placeholders.",
        )

    severity_rank = {"high": 0, "medium": 1, "low": 2}
    risks.sort(key=lambda item: severity_rank.get(item["severity"], 3))
    return risks, trusts


def _detect_dataset_shift_fp_risk(
    predicted_class: int,
    features: dict[str, Any],
    tld_encoding: float | None,
    tld_known: bool,
    local_contribs: list[tuple[str, float, Any]] | None,
) -> str | None:
    """Flag Phishing verdicts driven predominantly by format/www. distribution shift.

    Uses only objective model contribution values (`pred_contrib=True`) and generic
    security indicators — never hardcodes or whitelists any domain name.
    """
    if predicted_class != 1 or not local_contribs:
        return None

    # Do not raise a shift alert if any concrete malicious/suspicious indicator fired
    if (
        int(features.get("IsDomainIP") or 0) == 1
        or int(features.get("HasObfuscation") or 0) == 1
        or int(features.get("HasSensitiveWord") or 0) == 1
        or int(features.get("HasExternalFormSubmit") or 0) == 1
        or int(features.get("PasswordNoCopyright") or 0) == 1
        or features.get("IsHTTPS") == 0
        or (features.get("TotalRefs") is not None and float(features["TotalRefs"]) < 20)
        or (tld_encoding is not None and (not tld_known or tld_encoding > 0.50))
    ):
        return None

    shift_features = {"LargestLineLength", "LineOfCode", "NoOfSubDomain"}
    pos_total = sum(c for _, c, _ in local_contribs if c > 0)
    pos_shift = sum(c for name, c, _ in local_contribs if name in shift_features and c > 0)
    if pos_total <= 0 or pos_shift < 8.0 or (pos_shift / pos_total) < 0.70:
        return None

    drivers = [
        f"`{name}` ({c:+.1f} logit)"
        for name, c, _ in local_contribs
        if name in shift_features and c >= 1.0
    ]
    driver_txt = ", ".join(drivers) if drivers else "HTML line formatting / subdomain count"
    return (
        f"Possible false positive due to training-data distribution shift: "
        f"{pos_shift / pos_total:.0%} of the positive phishing log-odds came from "
        f"{driver_txt} (common on modern minified pages or bare domains without `www.`), "
        f"while no concrete phishing indicators (external form submit, IP host, HTTP, "
        f"obfuscation, sensitive URL word, high-risk TLD, or low hyperlink count) fired. "
        f"The raw model verdict is preserved unchanged for integrity."
    )


def evaluate_scan_readiness(
    features: dict[str, Any],
    required_features: list[str],
    *,
    fetch_status: str,
    error_message: str | None = None,
) -> tuple[bool, float, list[str], str | None]:
    """Validate whether live extracted features are complete enough for ML inference.

    Returns:
        (is_assessable, completeness_pct, missing_critical, inconclusive_reason)
    """
    total = len(required_features)
    missing = [f for f in required_features if not _is_available(features.get(f))]
    extracted = total - len(missing)
    completeness_pct = round((extracted / total) * 100.0, 1) if total else 0.0

    missing_critical = [
        f for f in CRITICAL_ASSESSMENT_FEATURES if f in required_features and not _is_available(features.get(f))
    ]

    if fetch_status != "ok":
        status_reasons = {
            "url_only": "Live HTML fetch was disabled; URL-only features are insufficient for a reliable verdict.",
            "reserved_ip": error_message or "Target is a reserved or non-global IP address; live content scan skipped.",
            "timeout": error_message or "Target timed out before HTML content could be retrieved.",
            "connection_error": error_message or "DNS/network connection failed; webpage content could not be retrieved.",
            "nxdomain": error_message or "DNS returned NXDOMAIN (RCODE 3): domain does not exist.",
            "dns_no_answer": error_message or "DNS resolved the domain name, but no A or AAAA address records exist.",
            "ssl_error": error_message or "TLS/SSL verification failed; page content was not fetched.",
            "http_error": error_message or "Target returned an HTTP error or bot-challenge status; page parsing skipped.",
            "non_html": error_message or "Target returned non-HTML content; webpage structural features unavailable.",
            "redirect_error": error_message or "Exceeded redirect limit before reaching target page.",
            "fetch_error": error_message or "HTTP fetch failed; page content unavailable.",
        }
        return False, completeness_pct, missing_critical, status_reasons.get(
            fetch_status, error_message or f"Live fetch status '{fetch_status}' prevented reliable feature extraction."
        )

    if missing_critical:
        return (
            False,
            completeness_pct,
            missing_critical,
            f"Missing critical model features required for reliable classification: {', '.join(missing_critical)}.",
        )

    if completeness_pct < MIN_COMPLETENESS_PCT:
        return (
            False,
            completeness_pct,
            missing_critical,
            f"Feature completeness ({completeness_pct:.1f}%, {extracted}/{total}) is below the required {MIN_COMPLETENESS_PCT:.0f}% threshold.",
        )

    return True, completeness_pct, [], None


def build_inconclusive_url_advisories(
    fetch_status: str,
    error_message: str | None = None,
    features: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Build non-verdict URL-level typosquatting and TLS certificate advisories.

    These advisories highlight concrete risk signals already observed before a scan
    abstained, without ever turning an Unable to Assess result into Phishing or Legitimate.
    """
    advisories: list[dict[str, str]] = []

    if features:
        raw_score = features.get("DomainBrandTyposquatScore")
        if _is_available(raw_score):
            try:
                score_val = float(raw_score)
            except (TypeError, ValueError):
                score_val = 0.0
            if score_val > 0.0:
                advisories.append({
                    "severity": "high" if score_val >= 85.0 else "medium",
                    "title": f"Possible Brand Lookalike Domain (DomainBrandTyposquatScore = {score_val:.0f})",
                    "detail": (
                        "Lexical URL analysis detected similarity to a well-known brand name before live fetch failed. "
                        "This scan remains Unable to Assess (no binary verdict assigned) — verify the exact domain spelling "
                        "independently before visiting or trusting it."
                    ),
                })

    if fetch_status == "ssl_error":
        err_low = (error_message or "").lower()
        if any(tok in err_low for tok in ("hostname mismatch", "doesn't match", "not valid for")):
            advisories.append({
                "severity": "high",
                "title": "TLS Hostname Mismatch Detected",
                "detail": (
                    "The server presented a TLS/SSL certificate that is not valid for this hostname. "
                    "Mismatched certificates can indicate misconfiguration, parking, interception, or impersonation. "
                    "PhishShield-X refused to bypass TLS verification — do not click past browser certificate warnings."
                ),
            })
        elif "expired" in err_low:
            advisories.append({
                "severity": "medium",
                "title": "Expired TLS Certificate",
                "detail": (
                    "The server's TLS/SSL certificate has expired. PhishShield-X refused to bypass TLS verification; "
                    "avoid entering sensitive information until the certificate is valid."
                ),
            })
        elif "self-signed" in err_low or "unable to get local issuer" in err_low:
            advisories.append({
                "severity": "high",
                "title": "Untrusted / Self-Signed TLS Certificate",
                "detail": (
                    "The server's TLS/SSL certificate could not be verified against a trusted certificate authority. "
                    "PhishShield-X refused to bypass TLS verification."
                ),
            })
        else:
            advisories.append({
                "severity": "medium",
                "title": "TLS/SSL Certificate Verification Failed",
                "detail": (
                    "The server failed TLS certificate validation. PhishShield-X refused to bypass verification — "
                    "treat this site with caution until verified independently."
                ),
            })

    return advisories


def build_incomplete_guidance(
    *,
    fetch_status: str,
    reason: str,
    error_message: str | None = None,
    missing_critical: list[str] | None = None,
    features: dict[str, Any] | None = None,
    http_status: int | None = None,
) -> dict[str, Any]:
    """Return structured, user-facing safety guidance for an Unable to Assess result."""
    exact_reason = (error_message or reason or "Required live webpage features could not be extracted.").strip()
    is_http_404 = fetch_status == "http_error" and http_status == 404
    page_availability_note: str | None = None
    next_steps_map = {
        "timeout": (
            "The server did not respond before the timeout expired. It may be slow, overloaded, or blocking automated connections. "
            "Try clicking Retry Scan in a moment."
        ),
        "connection_error": (
            "DNS lookup or TCP connection failed (e.g., SERVFAIL, network outage, or unreachable server). "
            "Check your internet connection and click Retry Scan when connectivity is restored."
        ),
        "dns_no_answer": (
            "The domain exists in DNS but returned no A or AAAA IP address records. "
            "It may be misconfigured, parked without a web host, or used only for email. Try again later if DNS changes are propagating."
        ),
        "ssl_error": (
            "TLS/SSL certificate verification failed. PhishShield-X intentionally does not bypass certificate errors. "
            "Inspect the site's certificate carefully in a secure environment before trusting it."
        ),
        "http_error": (
            "The server returned an HTTP error or bot-protection challenge page (e.g., 403, 429, 5xx). "
            "PhishShield-X refused to parse the error page so it would not distort the prediction. Retry later if rate-limited."
        ),
        "non_html": (
            "The target returned a non-HTML resource (e.g., PDF, image, JSON, or binary file). "
            "Verify the URL points to a webpage before retrying."
        ),
        "redirect_error": (
            "The target exceeded the safe redirect limit before reaching a final page. "
            "Excessive redirect chains are risky — inspect carefully before visiting."
        ),
        "reserved_ip": (
            "This URL points to a private, loopback, link-local, or RFC 5737 documentation IP address. "
            "Outbound scans to non-public IPs are skipped for security. Use a publicly reachable HTTP(S) URL to run a full assessment."
        ),
        "url_only": (
            "Live HTML fetching was disabled, so webpage content, link graph, and resource features were not collected. "
            "Click Retry Live Scan to fetch the webpage and complete the assessment."
        ),
    }
    if is_http_404:
        exact_reason = (
            "The domain resolved and its server responded, but the requested page path returned HTTP 404 (Not Found). "
            "HTML features were left unavailable rather than scoring a 404 error page."
        )
        action_tip = (
            "Domain legitimacy is separate from requested-page availability: a legitimate domain may return HTTP 404 "
            "for a mistyped, moved, or removed URL path. This is NOT a nonexistent domain (NXDOMAIN), and HTTP 404 "
            "does NOT mean the website is phishing. Check the URL path, or inspect the domain's main page if you trust it."
        )
        page_availability_note = (
            "Domain reachable · Requested page not found (HTTP 404) · Not scored as Phishing or Legitimate"
        )
    else:
        action_tip = next_steps_map.get(
            fetch_status,
            "Verify that the website is publicly reachable and returns standard HTML, then click Retry Scan.",
        )
    advisories = build_inconclusive_url_advisories(fetch_status, error_message or reason, features)
    return {
        "safety_warning": (
            "Unable to Assess does NOT mean this website is safe or legitimate. "
            "Do not enter passwords, OTPs, personal data, or payment details until you verify it independently."
        ),
        "exact_reason": exact_reason,
        "action_tip": action_tip,
        "page_availability_note": page_availability_note,
        "missing_critical": list(missing_critical or []),
        "advisories": advisories,
        "retry_label": "🔄 Retry Live Scan" if fetch_status == "url_only" else "🔄 Retry Scan",
    }


def build_not_found_guidance(
    *,
    reason: str,
    error_message: str | None = None,
    features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return structured, user-facing guidance for a Website Not Found (NXDOMAIN) result."""
    exact_reason = (error_message or reason or "DNS returned NXDOMAIN (RCODE 3): domain does not exist.").strip()
    brand_note: str | None = None
    if features:
        raw_score = features.get("DomainBrandTyposquatScore")
        if _is_available(raw_score):
            try:
                score_val = float(raw_score)
            except (TypeError, ValueError):
                score_val = 0.0
            if score_val > 0.0:
                brand_note = (
                    f"Lexical URL note: this domain name resembles a well-known brand "
                    f"(DomainBrandTyposquatScore = {score_val:.0f}). Because DNS returned NXDOMAIN, "
                    "it was NOT classified as Phishing or Legitimate — double-check the spelling carefully."
                )
    return {
        "safety_warning": (
            "Website Not Found does NOT mean this URL is permanently safe. "
            "Unregistered domains can be registered later, and typos can point to lookalike sites."
        ),
        "exact_reason": exact_reason,
        "action_tip": (
            "Double-check the URL spelling and domain extension (TLD), confirm the link source, "
            "and click Retry Scan if the domain was just registered or DNS records are propagating."
        ),
        "brand_note": brand_note,
        "retry_label": "🔄 Retry Scan",
    }


def _build_explanation_summary(
    verdict: str,
    local_contribs: list[tuple[str, float, Any]] | None,
    *,
    reason: str | None = None,
) -> str:
    if verdict == "Website Not Found":
        return reason or "DNS returned NXDOMAIN (RCODE 3): domain does not exist."
    if verdict == "Unable to Assess":
        return reason or "Insufficient live webpage features for reliable classification."
    if not local_contribs:
        return f"Classified as {verdict} based on the saved model pipeline and threshold."
    if verdict == "Phishing":
        top = [(n, c) for n, c, _ in local_contribs if c > 0][:3]
        if top:
            parts = ", ".join(f"{n} ({c:+.2f})" for n, c in top)
            return f"Top log-odds drivers toward Phishing: {parts}."
    else:
        top = [(n, c) for n, c, _ in local_contribs if c < 0][:3]
        if top:
            parts = ", ".join(f"{n} ({c:+.2f})" for n, c in top)
            return f"Top log-odds drivers toward Legitimate: {parts}."
    return f"Classified as {verdict} based on aggregate model log-odds."


def assess_unable_to_assess(
    features: dict[str, Any],
    bundle: ModelBundleInfo,
    *,
    fetch_status: str,
    error_message: str | None,
    missing_features: list[str],
    reason: str,
) -> RiskAssessment:
    """Create an honest inconclusive outcome without running binary phishing inference."""
    total = len(bundle.features)
    extracted_count = total - len(missing_features)
    completeness_pct = round((extracted_count / total) * 100.0, 1) if total else 0.0
    risk_factors, trust_factors = _analyze_signals(features, bundle)
    tld_enc, tld_known = get_tld_risk_encoding(features.get("TLD"), bundle)

    confidence_note = (
        f"Unable to Assess ({extracted_count}/{total} features extracted, {completeness_pct:.1f}% complete). "
        f"{reason} Binary ML prediction was intentionally skipped so an unreachable, blocked, or "
        f"incomplete scan is never falsely labeled as Phishing or given an artificial 100/100 score."
    )

    return RiskAssessment(
        verdict="Unable to Assess",
        predicted_class=None,
        phishing_probability=None,
        legitimate_probability=None,
        threshold=bundle.threshold,
        risk_score=None,
        risk_level="Inconclusive",
        risk_color="#94a3b8",
        confidence_note=confidence_note,
        is_partial_scan=True,
        extracted_count=extracted_count,
        total_features=total,
        missing_features=list(missing_features),
        risk_factors=risk_factors,
        trust_factors=trust_factors,
        tld_encoding=tld_enc,
        tld_known=tld_known,
        dataset_shift_warning=None,
        is_assessable=False,
        completeness_pct=completeness_pct,
        model_confidence=None,
        explanation_summary=_build_explanation_summary("Unable to Assess", None, reason=reason),
    )


def assess_website_not_found(
    features: dict[str, Any],
    bundle: ModelBundleInfo,
    *,
    error_message: str | None,
    missing_features: list[str],
    reason: str,
) -> RiskAssessment:
    """Create a distinct Website Not Found outcome on explicit DNS NXDOMAIN (RCODE 3)."""
    total = len(bundle.features)
    extracted_count = total - len(missing_features)
    completeness_pct = round((extracted_count / total) * 100.0, 1) if total else 0.0
    risk_factors, trust_factors = _analyze_signals(features, bundle)
    tld_enc, tld_known = get_tld_risk_encoding(features.get("TLD"), bundle)

    confidence_note = (
        f"Website Not Found ({extracted_count}/{total} URL-only features parsed, {completeness_pct:.1f}% complete). "
        f"{reason} Binary ML prediction was intentionally skipped because the domain does not exist in DNS."
    )

    return RiskAssessment(
        verdict="Website Not Found",
        predicted_class=None,
        phishing_probability=None,
        legitimate_probability=None,
        threshold=bundle.threshold,
        risk_score=None,
        risk_level="Not Found",
        risk_color="#c084fc",
        confidence_note=confidence_note,
        is_partial_scan=True,
        extracted_count=extracted_count,
        total_features=total,
        missing_features=list(missing_features),
        risk_factors=risk_factors,
        trust_factors=trust_factors,
        tld_encoding=tld_enc,
        tld_known=tld_known,
        dataset_shift_warning=None,
        is_assessable=False,
        completeness_pct=completeness_pct,
        model_confidence=None,
        explanation_summary=_build_explanation_summary("Website Not Found", None, reason=reason),
    )


def assess_risk(
    phishing_prob: float,
    legit_prob: float,
    predicted_class: int,
    features: dict[str, Any],
    bundle: ModelBundleInfo,
    missing_features: list[str] | None = None,
    local_contribs: list[tuple[str, float, Any]] | None = None,
) -> RiskAssessment:
    """Build a complete RiskAssessment from model probabilities and extracted features."""
    missing = list(missing_features or [])
    total = len(bundle.features)
    extracted_count = total - len(missing)
    completeness_pct = round((extracted_count / total) * 100.0, 1) if total else 0.0
    is_partial = len(missing) > 0

    verdict = "Phishing" if predicted_class == 1 else "Legitimate"
    model_confidence = round(max(float(phishing_prob), float(legit_prob)), 6)
    risk_score = compute_calibrated_risk_score(phishing_prob, bundle.threshold)
    risk_level, risk_color = score_to_risk_level(risk_score)
    risk_factors, trust_factors = _analyze_signals(features, bundle)
    tld_enc, tld_known = get_tld_risk_encoding(features.get("TLD"), bundle)

    if is_partial:
        confidence_note = (
            f"Minor partial scan ({extracted_count}/{total} features, {completeness_pct:.1f}% complete). "
            f"Missing non-critical feature(s) ({', '.join(missing)}) were left as NaN (not fabricated)."
        )
    elif bundle.version == "v1" and features.get("PathLength", 0) and float(features.get("PathLength", 0)) > 0:
        confidence_note = (
            f"All {total}/{total} features extracted. Note: this URL has a non-root path; "
            f"because Model V1's threshold ({bundle.threshold:.3e}) is strongly tuned for recall and "
            "most legitimate training URLs are root homepages, non-root legitimate pages can "
            "occasionally receive elevated scores."
        )
    else:
        ver_label = f"Model {bundle.version.upper()}" + (f" ({bundle.variant_name})" if bundle.variant_name else "")
        cal_tag = " · Platt-calibrated" if bundle.platt_params else ""
        confidence_note = (
            f"Full scan ({total}/{total} features, 100% complete). Verdict uses {ver_label}{cal_tag} "
            f"with validation-selected threshold ({bundle.threshold:.6g})."
        )

    dataset_shift_warning = (
        None
        if is_partial
        else _detect_dataset_shift_fp_risk(
            predicted_class, features, tld_enc, tld_known, local_contribs
        )
    )

    return RiskAssessment(
        verdict=verdict,
        predicted_class=predicted_class,
        phishing_probability=phishing_prob,
        legitimate_probability=legit_prob,
        threshold=bundle.threshold,
        risk_score=risk_score,
        risk_level=risk_level,
        risk_color=risk_color,
        confidence_note=confidence_note,
        is_partial_scan=is_partial,
        extracted_count=extracted_count,
        total_features=total,
        missing_features=missing,
        risk_factors=risk_factors,
        trust_factors=trust_factors,
        tld_encoding=tld_enc,
        tld_known=tld_known,
        dataset_shift_warning=dataset_shift_warning,
        is_assessable=True,
        completeness_pct=completeness_pct,
        model_confidence=model_confidence,
        explanation_summary=_build_explanation_summary(verdict, local_contribs),
    )
