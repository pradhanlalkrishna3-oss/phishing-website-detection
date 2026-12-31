"""Model V3 compromise-aware, transport-balanced feature engineering module.

Single source of truth executed identically during:
  1. Offline raw-HTML dataset extraction (e.g., PhreshPhish Parquet archives).
  2. Live Streamlit URL scanning (combined with existing `src/feature_extractor.py`).

Design guarantees:
- Preserves all deep-link-safe V2.1 URL/lexical & HTML features (never re-adds
  `PathLength`, `PathDepth`, `NoOfOtherSpecialCharsInURL`, `SpacialCharRatioInURL`,
  `URLLength`, `NoOfLettersInURL`, `LetterRatioInURL`, `LineOfCode`, or
  `LargestLineLength`).
- Replaces `TrustSignals` (which required live `/robots.txt`) with
  `PageTrustSignals` (5 HTML+scheme signals computable identically from both
  offline HTML snapshots and live scans — zero dataset-source NaN leakage).
- Adds 13 domain-agnostic compromise & transport-interaction features:
    * Transport: `InsecurePasswordOrForm`
    * Path-based (deep-link safe): `HasSuspiciousCMSPath`,
      `HasDynamicScriptInAssetDir`, `BrandInPathMismatch`,
      `PathCredentialKeyword`, `HasOpenRedirectParam`,
      `DomainBrandTyposquatScore`
    * Webpage-based: `TitleHostBrandMismatch`, `HasMetaRefreshExternal`,
      `HasObfuscatedJS`, `PasswordExternalForm`, `ExternalAssetRatio`,
      `CrossDomainLinkSkew`
- Zero domain whitelisting, zero fabricated missing values.
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse

from bs4 import BeautifulSoup
import pandas as pd

from src.feature_extractor import (
    _host_without_port,
    _is_ip_address,
    _registrable_domain,
    parse_html_features,
)
from src.features_v2 import extract_v2_url_features, registrable_domain_from_url

# Exact 47 V2.1 base features measurable identically from raw HTML + URL
# (excludes `Robots`, `NoOfURLRedirect`, `NoOfSelfRedirect`, and `Robots`-dependent `TrustSignals`).
V3_BASE_SHARED_FEATURES = [
    "DomainLength",
    "IsDomainIP",
    "CharContinuationRate",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "IsHTTPS",
    "DomainHyphens",
    "DomainDigits",
    "DomainEntropy",
    "HasSensitiveWord",
    "HasTitle",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
    "HasFavicon",
    "IsResponsive",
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
    "PageTrustSignals",
    "PasswordNoCopyright",
    "TLD",
]

V3_TRANSPORT_FEATURES = ["InsecurePasswordOrForm"]

V3_PATH_FEATURES = [
    "HasSuspiciousCMSPath",
    "HasDynamicScriptInAssetDir",
    "BrandInPathMismatch",
    "PathCredentialKeyword",
    "HasOpenRedirectParam",
    "DomainBrandTyposquatScore",
]

V3_HTML_FEATURES = [
    "TitleHostBrandMismatch",
    "HasMetaRefreshExternal",
    "HasObfuscatedJS",
    "PasswordExternalForm",
    "ExternalAssetRatio",
    "CrossDomainLinkSkew",
]

# Full 61-feature schema (48 shared base + 1 transport + 6 path + 6 HTML)
V3_ALL_FEATURES = (
    list(V3_BASE_SHARED_FEATURES)
    + list(V3_TRANSPORT_FEATURES)
    + list(V3_PATH_FEATURES)
    + list(V3_HTML_FEATURES)
)

# Feature sets used for disciplined ablation (V3-Exp1 .. V3-Exp5)
V3_FEATURE_SETS: dict[str, list[str]] = {
    # Exp1: 48 shared base features only (no new V3 compromise indicators)
    "v3_base_48": list(V3_BASE_SHARED_FEATURES),
    # Shared tabular+URL schema (PhiUSIIL + PhreshPhish fusion — NO raw-HTML-only cols that would be NaN in PhiUSIIL)
    "v3_shared_56": (
        list(V3_BASE_SHARED_FEATURES)
        + list(V3_TRANSPORT_FEATURES)
        + list(V3_PATH_FEATURES)
        + ["PasswordExternalForm"]
    ),
    # Exp2/Exp3: Full 61 V3 features with IsHTTPS included
    "v3_full_61": list(V3_ALL_FEATURES),
    # Exp4: Full minus standalone IsHTTPS (interaction-only InsecurePasswordOrForm)
    "v3_full_no_ishttps_60": [f for f in V3_ALL_FEATURES if f != "IsHTTPS"],
}

# Curated brand dictionary for path/title/typosquat impersonation detection
# (strict token-boundary matching prevents substring collisions like 'pineapple' or 'purchase').
V3_BRAND_TOKENS: tuple[str, ...] = (
    "paypal", "chase", "bankofamerica", "wellsfargo", "citibank", "hsbc",
    "barclays", "santander", "americanexpress", "amex", "mastercard", "discover",
    "capitalone", "usps", "fedex", "dhl", "royalmail", "microsoft", "office365",
    "outlook", "onedrive", "sharepoint", "apple", "icloud", "google", "gmail",
    "amazon", "netflix", "spotify", "adobe", "dropbox", "docusign", "intuit",
    "turbotax", "quickbooks", "linkedin", "facebook", "instagram", "whatsapp",
    "telegram", "tiktok", "roblox", "steam", "metamask", "coinbase", "binance",
    "uniswap", "kraken", "ledger", "trezor", "phantom", "opensea", "verizon",
    "tmobile", "xfinity", "comcast", "naver", "rakuten", "yahoo", "booking",
    "airbnb", "ebay", "betwinner", "att", "meta", "usbank", "schwab", "fidelity",
    "robinhood", "venmo", "zelle", "cashapp", "stripe", "shopify", "wordpress",
)

# Minimum brand length allowed for fuzzy Damerau-Levenshtein typosquatting (avoids short-word collisions)
_TYPOSQUAT_BRANDS: tuple[str, ...] = tuple(b for b in V3_BRAND_TOKENS if len(b) >= 6)

# Official corporate sibling labels so e.g. 'office365' on microsoft.com or 'youtube' on google.com
# is not counted as a brand-mismatch compromise indicator.
_BRAND_OWNER_LABELS: dict[str, frozenset[str]] = {
    "office365": frozenset({"microsoft", "office", "live", "microsoftonline", "sharepoint"}),
    "outlook": frozenset({"microsoft", "office", "live", "outlook", "microsoftonline"}),
    "onedrive": frozenset({"microsoft", "office", "live", "onedrive", "sharepoint"}),
    "sharepoint": frozenset({"microsoft", "office", "live", "sharepoint"}),
    "icloud": frozenset({"apple", "icloud", "me"}),
    "gmail": frozenset({"google", "gmail"}),
    "facebook": frozenset({"facebook", "fb", "meta", "messenger"}),
    "instagram": frozenset({"instagram", "facebook", "meta"}),
    "whatsapp": frozenset({"whatsapp", "facebook", "meta"}),
    "meta": frozenset({"meta", "facebook", "instagram", "whatsapp", "oculus"}),
    "bankofamerica": frozenset({"bankofamerica", "bofa"}),
    "americanexpress": frozenset({"americanexpress", "amex"}),
    "amex": frozenset({"americanexpress", "amex"}),
    "turbotax": frozenset({"intuit", "turbotax"}),
    "quickbooks": frozenset({"intuit", "quickbooks"}),
    "att": frozenset({"att"}),
    "tmobile": frozenset({"tmobile", "t-mobile"}),
    "xfinity": frozenset({"xfinity", "comcast"}),
    "comcast": frozenset({"xfinity", "comcast"}),
}

# Precompiled token-boundary regexes for fast scanning
_BRAND_REGEX_MAP: dict[str, re.Pattern[str]] = {
    b: re.compile(rf"(?<![a-z0-9]){re.escape(b)}(?![a-z0-9])", re.IGNORECASE)
    for b in V3_BRAND_TOKENS
}

# Risky CMS / static asset directories executing dynamic server scripts (or HTML inside WP internals)
_SUSPICIOUS_CMS_SCRIPT_RE = re.compile(
    r"/(?:wp-includes|wp-content/uploads|wp-content/plugins|wp-content/themes|"
    r"wp-admin/css|wp-admin/js|wp-admin/images|wp-admin/includes|"
    r"css|js|images|img|fonts|tmp|temp|cache|cgi-bin|uploads|vendor)"
    r"/(?:[^?#]*/)?[^/?#]+\.(?:php\d?|phtml|asp|aspx|jsp|cgi)(?:$|[/?#])",
    re.IGNORECASE,
)
_SUSPICIOUS_WP_HTML_RE = re.compile(
    r"/(?:wp-includes|wp-content/uploads|wp-admin/css|wp-admin/js|cgi-bin|tmp|cache)"
    r"/(?:[^?#]*/)?[^/?#]+\.(?:html?|shtml)(?:$|[/?#])",
    re.IGNORECASE,
)
_DYNAMIC_SCRIPT_EXT_RE = re.compile(r"\.(?:php\d?|phtml|asp|aspx|cgi)$", re.IGNORECASE)
_HEX_OR_NUM_SEG_RE = re.compile(r"^[0-9a-f]{6,}$|^\d{4,}$", re.IGNORECASE)
_KIT_FILENAME_RE = re.compile(
    r"^(?:card|verify|login|signin|sign-in|log-in|redirect|auth|update|confirm|"
    r"gate|post|send|submit|webscr|unlock|validate|wallet|otp|kyc|index\d+|"
    r"google|apple|paypal|microsoft|chase|dhl|office|amazon|facebook|meta)"
    r"\.(?:php\d?|phtml|asp|aspx|cgi)$",
    re.IGNORECASE,
)
_GENERIC_ASSET_DIRS = frozenset({
    "css", "js", "img", "images", "assets", "static", "media", "fonts",
    "tmp", "temp", "cache", "uploads", "files", "content", "includes",
    "wp-includes", "wp-content", "wp-admin", "web", "tl", "inc", "bin",
    "cgi-bin", "data", "dist", "lib", "libs", "theme", "themes", "plugin", "plugins",
})

_PATH_CRED_RE = re.compile(
    r"(?<![a-z0-9])(?:card\.php|login\.php|verify\.php|signin|sign-in|log-in|webscr|"
    r"otp|kyc|wallet|password|passwd|invoice|unlock|suspend|suspended|credential|"
    r"credentials|recover|recovery|re-auth|reauth|validate|confirm-account|"
    r"update-card|billing|auth-sso|account-verify|secure-login)(?![a-z0-9])",
    re.IGNORECASE,
)

_REDIRECT_PARAM_KEYS = frozenset({
    "url", "redirect", "redirect_uri", "redirect_url", "return", "return_to",
    "returnto", "next", "goto", "q", "target", "dest", "destination",
    "redir", "continue", "u", "r", "link", "to", "out",
})

_META_REFRESH_URL_RE = re.compile(r"url\s*=\s*['\"]?([^'\";>\s]+)", re.IGNORECASE)
_OBFUSCATED_JS_RE = re.compile(
    r"\beval\s*\(|\bunescape\s*\(|\batob\s*\(|\bString\.fromCharCode\s*\(|"
    r"\bdocument\.write\s*\(\s*unescape\s*\(|\bdecodeURIComponent\s*\(\s*escape\s*\(",
    re.IGNORECASE,
)

# Common leetspeak / visual homoglyph folding for brand typosquat detection
_HOMOGLYPH_MAP = str.maketrans({
    "0": "o",
    "1": "l",
    "3": "e",
    "4": "a",
    "5": "s",
    "6": "g",
    "7": "t",
    "8": "b",
    "@": "a",
    "$": "s",
})


def _fold_homoglyphs(text: str) -> str:
    s = text.lower().translate(_HOMOGLYPH_MAP)
    s = s.replace("rn", "m").replace("vv", "w")
    return s


def _damerau_levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    """Bounded optimal string alignment distance (fast early exit above `max_dist`)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    prev_prev: list[int] | None = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = i
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == b[j - 1] and prev_prev is not None:
                val = min(val, prev_prev[j - 2] + 1)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev_prev = prev
        prev = curr
    return prev[lb]


def _host_matches_brand(host_reg_label: str, brand: str) -> bool:
    clean_lbl = host_reg_label.lower().replace("-", "")
    if clean_lbl == brand:
        return True
    allowed = _BRAND_OWNER_LABELS.get(brand)
    if allowed and (host_reg_label.lower() in allowed or clean_lbl in allowed):
        return True
    return False


def _consonant_skeleton(text: str) -> str:
    return re.sub(r"[aeiouy]", "", text)


def _domain_brand_typosquat_score(hostname: str) -> float:
    """Compute best 0–100 typosquat similarity against `_TYPOSQUAT_BRANDS`.

    Returns 0.0 for exact official brand labels or unrelated words.
    Checks both the registrable label and individual hyphen/subdomain tokens
    using homoglyph folding, bounded Damerau-Levenshtein distance, and
    strict consonant-skeleton matching for vowel-swapped clones (e.g.
    `mateemask` vs `metamask`).
    """
    if not hostname or _is_ip_address(hostname):
        return 0.0
    reg = _registrable_domain(hostname)
    reg_label = reg.split(".", 1)[0].lower() if reg else ""
    if not reg_label:
        return 0.0

    # If the registrable domain itself IS an exact known brand, skip
    if reg_label in V3_BRAND_TOKENS:
        return 0.0

    host_no_www = hostname.lower().rstrip(".")
    if host_no_www.startswith("www."):
        host_no_www = host_no_www[4:]
    raw_tokens = [reg_label, reg_label.replace("-", "")]
    for part in re.split(r"[\.\-_]", host_no_www):
        if len(part) >= 6:
            raw_tokens.append(part)
    folded_tokens: list[tuple[str, str]] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if len(tok) < 5 or tok in seen:
            continue
        seen.add(tok)
        folded_tokens.append((tok, _fold_homoglyphs(tok)))

    best_score = 0.0
    for orig, folded in folded_tokens:
        for brand in _TYPOSQUAT_BRANDS:
            if _host_matches_brand(reg_label, brand):
                continue
            if folded == brand and orig != brand:
                return 100.0
            compare_targets = [folded]
            blen = len(brand)
            if len(folded) > blen + 2:
                compare_targets.append(folded[:blen])
                compare_targets.append(folded[-blen:])
            b_skel = _consonant_skeleton(brand) if blen >= 7 else ""
            for cand in compare_targets:
                dist = _damerau_levenshtein(cand, brand, max_dist=3)
                if dist == 0 and orig != brand:
                    best_score = max(best_score, 96.0)
                elif 1 <= dist <= 2:
                    ratio = 1.0 - (dist / max(len(cand), blen))
                    min_ratio = 0.72 if dist == 2 else 0.78
                    if blen == 6 and dist == 2:
                        continue
                    if ratio >= min_ratio:
                        best_score = max(best_score, round(ratio * 100.0, 2))
                elif (
                    dist == 3
                    and blen >= 7
                    and len(cand) >= 7
                    and abs(len(cand) - blen) <= 2
                    and cand[0] == brand[0]
                    and cand[-1] == brand[-1]
                    and _consonant_skeleton(cand) == b_skel
                ):
                    # Vowel-swapped/doubled typosquat like mateemask -> metamask
                    ratio = 1.0 - (dist / max(len(cand), blen))
                    if ratio >= 0.65:
                        best_score = max(best_score, round(ratio * 100.0 + 10.0, 2))
    return min(best_score, 100.0)


def extract_v3_path_features(raw_url: str) -> dict[str, Any]:
    """Compute the 6 deep-link-safe path/query/typosquat compromise indicators."""
    text = (raw_url or "").strip()
    if "://" not in text:
        text = f"https://{text}"

    parsed = urlparse(text)
    hostname = _host_without_port(parsed.netloc)
    reg_domain = _registrable_domain(hostname)
    reg_label = reg_domain.split(".", 1)[0].lower() if (reg_domain and not _is_ip_address(hostname)) else ""

    path_decoded = unquote(parsed.path or "")
    path_lower = path_decoded.lower()
    segments = [s for s in path_lower.split("/") if s]

    # 1. HasSuspiciousCMSPath
    has_suspicious_cms = int(
        bool(_SUSPICIOUS_CMS_SCRIPT_RE.search(path_lower) or _SUSPICIOUS_WP_HTML_RE.search(path_lower))
    )

    # 2. HasDynamicScriptInAssetDir
    has_dyn_asset = 0
    if segments and _DYNAMIC_SCRIPT_EXT_RE.search(segments[-1]):
        filename = segments[-1]
        dirs = segments[:-1]
        if _KIT_FILENAME_RE.match(filename):
            has_dyn_asset = 1
        elif len(dirs) >= 1 and any(d in _GENERIC_ASSET_DIRS or _HEX_OR_NUM_SEG_RE.match(d) for d in dirs):
            has_dyn_asset = 1
        elif len(dirs) >= 2 and all(len(d) <= 4 for d in dirs[:2]):
            has_dyn_asset = 1

    # 3. BrandInPathMismatch (strict token boundary)
    brand_in_path_mismatch = 0
    if path_lower and path_lower != "/":
        for brand, pat in _BRAND_REGEX_MAP.items():
            if pat.search(path_lower) and not _host_matches_brand(reg_label, brand):
                brand_in_path_mismatch = 1
                break

    # 4. PathCredentialKeyword
    path_cred_kw = int(bool(_PATH_CRED_RE.search(path_lower)))

    # 5. HasOpenRedirectParam
    has_open_redirect = 0
    if parsed.query:
        qs = parse_qs(parsed.query, keep_blank_values=False)
        for key, vals in qs.items():
            if key.lower() not in _REDIRECT_PARAM_KEYS:
                continue
            for v in vals:
                dec = unquote(v).strip()
                if dec.lower().startswith(("http://", "https://", "//")):
                    probe = f"https:{dec}" if dec.startswith("//") else dec
                    tp = urlparse(probe)
                    thost = _host_without_port(tp.netloc)
                    treg = _registrable_domain(thost) if thost else ""
                    if treg and reg_domain and treg != reg_domain:
                        has_open_redirect = 1
                        break
            if has_open_redirect:
                break

    # 6. DomainBrandTyposquatScore
    typo_score = _domain_brand_typosquat_score(hostname)

    return {
        "HasSuspiciousCMSPath": has_suspicious_cms,
        "HasDynamicScriptInAssetDir": has_dyn_asset,
        "BrandInPathMismatch": brand_in_path_mismatch,
        "PathCredentialKeyword": path_cred_kw,
        "HasOpenRedirectParam": has_open_redirect,
        "DomainBrandTyposquatScore": typo_score,
    }


def extract_v3_html_compromise_features(
    html_text: str,
    page_url: str,
    *,
    has_password_field: int,
    has_external_form_submit: int,
    page_title: str | None = None,
    soup: BeautifulSoup | None = None,
) -> dict[str, Any]:
    """Extract the 6 V3 webpage-level compromise indicators from static HTML."""
    parsed = urlparse(page_url if "://" in page_url else f"https://{page_url}")
    page_host = _host_without_port(parsed.netloc)
    page_reg = _registrable_domain(page_host)
    page_reg_label = page_reg.split(".", 1)[0].lower() if (page_reg and not _is_ip_address(page_host)) else ""

    if soup is None:
        soup = BeautifulSoup(html_text or "", "html.parser")

    # 1. TitleHostBrandMismatch
    if page_title is None:
        if soup.title and soup.title.string:
            page_title = soup.title.string.strip()
        elif soup.title:
            page_title = soup.title.get_text(" ", strip=True)
        else:
            page_title = ""
    title_host_brand_mismatch = 0
    if page_title:
        for brand, pat in _BRAND_REGEX_MAP.items():
            if pat.search(page_title) and not _host_matches_brand(page_reg_label, brand):
                title_host_brand_mismatch = 1
                break

    # 2. HasMetaRefreshExternal
    has_meta_refresh_ext = 0
    for meta in soup.find_all("meta"):
        he = str(meta.get("http-equiv") or "").lower().strip()
        if he == "refresh":
            content = str(meta.get("content") or "")
            m = _META_REFRESH_URL_RE.search(content)
            if m:
                target = urljoin(page_url, m.group(1).strip())
                tp = urlparse(target)
                if tp.scheme in ("http", "https") and tp.netloc:
                    treg = _registrable_domain(_host_without_port(tp.netloc))
                    if treg and page_reg and treg != page_reg:
                        has_meta_refresh_ext = 1
                        break

    # 3. HasObfuscatedJS
    has_obf_js = 0
    for sc in soup.find_all("script"):
        txt = sc.get_text()
        if txt and _OBFUSCATED_JS_RE.search(txt):
            has_obf_js = 1
            break

    # 4. PasswordExternalForm
    pw_ext_form = int(int(has_password_field) == 1 and int(has_external_form_submit) == 1)

    # 5. ExternalAssetRatio (img src, link stylesheet href, script src)
    asset_total = 0
    asset_ext = 0
    asset_candidates: list[str] = []
    for img in soup.find_all("img"):
        src = img.get("src")
        if src:
            asset_candidates.append(str(src).strip())
    for lnk in soup.find_all("link"):
        rels = " ".join(lnk.get("rel") or []).lower() if isinstance(lnk.get("rel"), list) else str(lnk.get("rel") or "").lower()
        if "stylesheet" in rels and lnk.get("href"):
            asset_candidates.append(str(lnk.get("href")).strip())
    for sc in soup.find_all("script"):
        src = sc.get("src")
        if src:
            asset_candidates.append(str(src).strip())

    for ref in asset_candidates:
        if not ref or ref.startswith(("data:", "blob:", "javascript:")):
            continue
        ap = urlparse(urljoin(page_url, ref))
        if ap.scheme in ("http", "https") and ap.netloc:
            asset_total += 1
            areg = _registrable_domain(_host_without_port(ap.netloc))
            if areg and page_reg and areg != page_reg:
                asset_ext += 1
    external_asset_ratio = round(asset_ext / asset_total, 6) if asset_total > 0 else 0.0

    # 6. CrossDomainLinkSkew (victim hotlinking: password form + >50% of <a> links point to 1 external domain)
    cross_domain_link_skew = 0
    if int(has_password_field) == 1:
        total_a = 0
        ext_counts: Counter[str] = Counter()
        for a_tag in soup.find_all("a"):
            href = a_tag.get("href")
            if not href:
                continue
            hs = str(href).strip()
            if not hs or hs.startswith(("#", "mailto:", "tel:", "sms:", "javascript:", "data:")):
                continue
            ap = urlparse(urljoin(page_url, hs))
            if ap.scheme in ("http", "https") and ap.netloc:
                total_a += 1
                areg = _registrable_domain(_host_without_port(ap.netloc))
                if areg and page_reg and areg != page_reg:
                    ext_counts[areg] += 1
        if total_a > 0 and ext_counts:
            top_count = ext_counts.most_common(1)[0][1]
            if top_count >= 3 and (top_count / total_a) > 0.50:
                cross_domain_link_skew = 1

    return {
        "TitleHostBrandMismatch": title_host_brand_mismatch,
        "HasMetaRefreshExternal": has_meta_refresh_ext,
        "HasObfuscatedJS": has_obf_js,
        "PasswordExternalForm": pw_ext_form,
        "ExternalAssetRatio": external_asset_ratio,
        "CrossDomainLinkSkew": cross_domain_link_skew,
    }


def _compute_insecure_password_or_form(features: dict[str, Any]) -> int | None:
    is_https = features.get("IsHTTPS")
    if is_https is None or (isinstance(is_https, float) and math.isnan(is_https)):
        return None
    if int(is_https) == 1:
        return 0
    # Only flag HTTP when at least one credential/payment indicator is present
    risk_keys = ("HasPasswordField", "HasExternalFormSubmit", "Pay", "Bank")
    vals = [features.get(k) for k in risk_keys]
    if any(v is not None and not (isinstance(v, float) and math.isnan(v)) and int(v) == 1 for v in vals):
        return 1
    if all(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals):
        return None
    return 0


def _compute_page_trust_signals(features: dict[str, Any]) -> int | None:
    keys = ("IsHTTPS", "HasFavicon", "IsResponsive", "HasDescription", "HasCopyrightInfo")
    if any(features.get(k) is None or (isinstance(features.get(k), float) and math.isnan(features.get(k))) for k in keys):
        return None
    return sum(int(features[k]) for k in keys)


def extract_v3_features_from_html(
    raw_url: str,
    html_text: str,
    *,
    required_features: list[str] | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Single-source-of-truth V3 feature extractor from raw URL + static HTML.

    Used identically during offline dataset construction (PhreshPhish Parquet)
    and unit tests. Never touches the network and never invents `Robots` or
    redirect flags.
    """
    text = (raw_url or "").strip()
    if "://" not in text:
        text = f"https://{text}"

    url_feats = extract_v2_url_features(text)
    path_feats = extract_v3_path_features(text)
    captured_v3_html: dict[str, Any] = {}

    def _on_before_strip(soup: BeautifulSoup, pw_flag: int, ext_form_flag: int, title_txt: str | None) -> None:
        captured_v3_html.update(
            extract_v3_html_compromise_features(
                html_text or "",
                text,
                has_password_field=pw_flag,
                has_external_form_submit=ext_form_flag,
                page_title=title_txt,
                soup=soup,
            )
        )

    html_base, page_title = parse_html_features(
        html_text or "",
        text,
        is_https=url_feats["IsHTTPS"],
        robots_flag=None,
        has_url_redirect=0,
        has_self_redirect=0,
        before_strip_callback=_on_before_strip,
    )
    merged: dict[str, Any] = {**url_feats, **html_base, **path_feats, **captured_v3_html}
    merged["PageTrustSignals"] = _compute_page_trust_signals(merged)
    merged["InsecurePasswordOrForm"] = _compute_insecure_password_or_form(merged)

    target_cols = required_features if required_features is not None else V3_ALL_FEATURES
    return {feat: merged.get(feat, None) for feat in target_cols}, page_title


def apply_v3_transforms_to_live_features(
    normalized_url: str,
    raw_features: dict[str, Any],
    html_text: str | None,
    required_features: list[str],
    *,
    page_title: str | None = None,
) -> dict[str, Any]:
    """Convert live-extracted features (+ raw HTML) into the exact V3 schema.

    Recomputes canonical `www.`-stripped URL metrics, all 6 path compromise
    indicators, `PageTrustSignals`, `InsecurePasswordOrForm`, and (when HTML
    was fetched cleanly) all 6 HTML compromise indicators. Unavailable values
    remain `None` — never fabricated.
    """
    v2_url = extract_v2_url_features(normalized_url)
    v3_path = extract_v3_path_features(normalized_url)
    merged = dict(raw_features)
    merged.update(v2_url)
    merged.update(v3_path)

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
    if _avail("HasPasswordField") and _avail("HasCopyrightInfo"):
        merged["PasswordNoCopyright"] = int(int(merged["HasPasswordField"]) == 1 and int(merged["HasCopyrightInfo"]) == 0)

    merged["PageTrustSignals"] = _compute_page_trust_signals(merged)
    merged["InsecurePasswordOrForm"] = _compute_insecure_password_or_form(merged)

    if html_text is not None and _avail("HasPasswordField") and _avail("HasExternalFormSubmit"):
        html_v3 = extract_v3_html_compromise_features(
            html_text,
            normalized_url,
            has_password_field=int(merged["HasPasswordField"]),
            has_external_form_submit=int(merged["HasExternalFormSubmit"]),
            page_title=page_title,
        )
        merged.update(html_v3)
    else:
        for k in V3_HTML_FEATURES:
            merged.setdefault(k, None)

    return {feat: merged.get(feat, None) for feat in required_features}


def build_v3_shared_dataframe_from_phiusiil(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Transform UCI PhiUSIIL CSV into the exact 56 shared V3 features (no raw-HTML-only NaNs).

    Returns:
        (X_shared_56, y_phish, domain_groups)
        where `y_phish = 1` means Phishing and `y_phish = 0` means Legitimate.
    """
    urls = raw_df["URL"].astype(str).tolist()
    url_rows = [{**extract_v2_url_features(u), **extract_v3_path_features(u)} for u in urls]
    url_df = pd.DataFrame(url_rows, index=raw_df.index)

    out = pd.DataFrame(index=raw_df.index)
    for col in url_df.columns:
        out[col] = url_df[col]

    passthrough_html = [
        "HasTitle", "DomainTitleMatchScore", "URLTitleMatchScore",
        "HasFavicon", "IsResponsive", "HasDescription", "NoOfPopup",
        "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
        "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
        "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS",
        "NoOfSelfRef", "NoOfEmptyRef", "NoOfExternalRef",
    ]
    for col in passthrough_html:
        out[col] = pd.to_numeric(raw_df[col], errors="coerce")

    out["TotalRefs"] = out["NoOfSelfRef"] + out["NoOfExternalRef"]
    out["ExternalRefRatio"] = (out["NoOfExternalRef"] / (out["TotalRefs"] + 1.0)).round(6)
    out["EmptyRefRatio"] = (
        out["NoOfEmptyRef"] / (out["TotalRefs"] + out["NoOfEmptyRef"] + 1.0)
    ).round(6)
    out["ResourceCount"] = out["NoOfImage"] + out["NoOfCSS"] + out["NoOfJS"]
    out["PageTrustSignals"] = (
        out["IsHTTPS"]
        + out["HasFavicon"]
        + out["IsResponsive"]
        + out["HasDescription"]
        + out["HasCopyrightInfo"]
    )
    out["PasswordNoCopyright"] = (
        (out["HasPasswordField"] == 1) & (out["HasCopyrightInfo"] == 0)
    ).astype(int)
    out["PasswordExternalForm"] = (
        (out["HasPasswordField"] == 1) & (out["HasExternalFormSubmit"] == 1)
    ).astype(int)
    out["InsecurePasswordOrForm"] = (
        (out["IsHTTPS"] == 0)
        & (
            (out["HasPasswordField"] == 1)
            | (out["HasExternalFormSubmit"] == 1)
            | (out["Pay"] == 1)
            | (out["Bank"] == 1)
        )
    ).astype(int)

    cols = V3_FEATURE_SETS["v3_shared_56"]
    out = out[cols]
    y_phish = (raw_df["label"] == 0).astype(int)
    groups = pd.Series([registrable_domain_from_url(u) for u in urls], index=raw_df.index)
    return out, y_phish, groups
