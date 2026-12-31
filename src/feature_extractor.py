"""Live URL, HTTP, and HTML feature extraction module for PhishShield-X.

Produces the exact 60 features expected by `phishing_model.joblib` (preserving
original PhiUSIIL feature names including `NoOfDegitsInURL`, `DegitRatioInURL`,
`SpacialCharRatioInURL`, and `NoOfiFrame`).

Strict honesty policy:
- Never invents or pads unavailable HTML / robots.txt / redirect features with
  synthetic zeros or averages.
- Any feature that cannot be measured due to DNS failure, timeout, SSL error,
  HTTP >= 400 error/challenge page, or non-HTML content is explicitly left as
  `None` (converted to `np.nan` at inference time) and recorded in
  `ExtractionResult.missing_features`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import ipaddress
import math
import re
import time
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
import requests
from requests.exceptions import (
    ConnectionError as ReqConnectionError,
    InvalidURL,
    RequestException,
    SSLError,
    Timeout,
    TooManyRedirects,
)

from src.config import (
    BRAND_URL_WORDS,
    MAX_HTML_BYTES,
    MAX_REDIRECTS,
    REQUEST_CONNECT_TIMEOUT,
    REQUEST_READ_TIMEOUT,
    ROBOTS_TIMEOUT,
    SENSITIVE_URL_WORDS,
    SOCIAL_DOMAINS,
    USER_AGENT,
)

# Common two-label public suffixes for accurate subdomain & same-domain detection
# without adding an external tldextract dependency. Note: the model's TLD feature
# uses single-label suffixes only (verified against TargetEncoder categories_).
_TWO_LABEL_SUFFIXES = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "net.uk",
    "co.in", "gov.in", "ac.in", "net.in", "org.in", "edu.in", "res.in", "nic.in",
    "com.au", "net.au", "org.au", "edu.au", "gov.au",
    "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp",
    "com.br", "org.br", "net.br", "gov.br",
    "co.nz", "org.nz", "net.nz", "govt.nz",
    "co.za", "org.za", "gov.za", "ac.za",
    "com.cn", "net.cn", "org.cn", "edu.cn", "gov.cn",
    "com.sg", "edu.sg", "gov.sg", "org.sg",
    "com.hk", "edu.hk", "gov.hk", "org.hk",
    "co.kr", "or.kr", "go.kr", "ac.kr",
    "com.mx", "org.mx", "gob.mx",
    "com.tr", "edu.tr", "gov.tr",
    "com.pk", "edu.pk", "gov.pk", "org.pk",
    "com.bd", "edu.bd", "gov.bd",
    "co.id", "ac.id", "go.id", "or.id",
    "com.my", "edu.my", "gov.my",
    "com.ph", "edu.ph", "gov.ph",
    "com.eg", "edu.eg", "gov.eg",
    "com.ng", "edu.ng", "gov.ng",
    "com.ar", "edu.ar", "gov.ar",
    "com.co", "edu.co", "gov.co",
})

_HEX_OBFUSCATION_RE = re.compile(r"%[0-9a-fA-F]{2}")
_POPUP_RE = re.compile(r"\b(?:window\.open|alert|confirm|prompt)\s*\(", re.IGNORECASE)
_COPYRIGHT_RE = re.compile(r"(?:©|&copy;|\bcopyright\b|\ball rights reserved\b)", re.IGNORECASE)
_BANK_RE = re.compile(
    r"\b(?:bank|banking|account number|routing number|iban|swift code|wire transfer|loan|mortgage|credit union)\b",
    re.IGNORECASE,
)
_PAY_RE = re.compile(
    r"\b(?:pay|payment|paypal|checkout|billing|credit card|debit card|invoice|visa|mastercard|stripe|upi|wallet)\b",
    re.IGNORECASE,
)
_CRYPTO_RE = re.compile(
    r"\b(?:crypto|cryptocurrency|bitcoin|btc|ethereum|eth|blockchain|binance|coinbase|metamask|nft|web3|airdrop|usdt)\b",
    re.IGNORECASE,
)
_JS_VOID_RE = re.compile(r"^\s*javascript\s*:", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)

_HTML_DEPENDENT_KEYS = (
    "LineOfCode",
    "LargestLineLength",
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
    "PasswordNoCopyright",
)


@dataclass
class ExtractionResult:
    """Output of a live URL scan."""

    input_url: str
    normalized_url: str
    final_url: str | None
    features: dict[str, Any]
    fetch_status: str  # "ok", "http_error", "non_html", "ssl_error", "timeout", "connection_error", "nxdomain", "dns_no_answer", "reserved_ip", "redirect_error", "fetch_error", "url_only"
    http_status: int | None
    content_type: str | None
    page_title: str | None
    redirect_chain: list[str] = field(default_factory=list)
    missing_features: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error_message: str | None = None
    duration_ms: int = 0
    html_bytes_read: int = 0
    raw_html: str | None = None


def validate_and_normalize_url(raw_url: str) -> tuple[str, list[str]]:
    """Validate user input and return a normalized HTTP(S) URL plus notes."""
    notes: list[str] = []
    text = (raw_url or "").strip()
    if not text:
        raise ValueError("Please enter a website URL to scan.")
    if any(ch.isspace() for ch in text):
        raise ValueError("URL must not contain whitespace characters.")

    if "://" not in text:
        # Reject non-HTTP explicit schemes like javascript:, data:, file:, ftp:
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:", text) and not re.match(
            r"^[a-zA-Z0-9.\-]+:\d+(?:/|$)", text
        ):
            scheme_hint = text.split(":", 1)[0].lower()
            raise ValueError(
                f"Unsupported URL scheme '{scheme_hint}:'. Only http:// and https:// URLs are supported."
            )
        text = f"https://{text}"
        notes.append("No scheme provided — normalized with 'https://'.")

    parsed = urlparse(text)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported URL scheme '{scheme}://'. Only http:// and https:// URLs are supported."
        )

    if not parsed.hostname:
        raise ValueError("Invalid URL: missing hostname/domain.")

    hostname = parsed.hostname.lower().rstrip(".")
    if not _is_ip_address(hostname) and ("." not in hostname and hostname != "localhost"):
        raise ValueError(f"Invalid hostname '{hostname}'. Please enter a full domain (e.g., https://example.com).")

    # Build clean netloc without default ports (80 for http, 443 for https)
    port = parsed.port
    default_port = 443 if scheme == "https" else 80
    host_fmt = f"[{hostname}]" if ":" in hostname else hostname
    netloc = f"{host_fmt}:{port}" if (port and port != default_port) else host_fmt

    if parsed.username or parsed.password:
        auth = parsed.username or ""
        if parsed.password:
            auth = f"{auth}:{parsed.password}"
        netloc = f"{auth}@{netloc}"
        notes.append("URL contains embedded credentials (userinfo) — a known phishing indicator.")

    # Match PhiUSIIL root homepage representation (no lone trailing slash)
    path = parsed.path or ""
    if path == "/" and not parsed.query and not parsed.fragment:
        path = ""

    normalized = f"{scheme}://{netloc}{path}"
    if parsed.query:
        normalized += f"?{parsed.query}"
    if parsed.fragment:
        normalized += f"#{parsed.fragment}"

    return normalized, notes


def _is_non_global_ip(host: str) -> tuple[bool, str | None]:
    """Return (True, reason) if host is a reserved, private, loopback, or non-global IP literal."""
    clean = host.strip("[]").lower()
    if clean == "localhost" or clean.endswith(".localhost"):
        return True, "Localhost addresses are non-public and cannot be scanned safely."
    try:
        ip = ipaddress.ip_address(clean)
    except ValueError:
        return False, None
    if not ip.is_global:
        return (
            True,
            f"Reserved/non-global IP address ({ip}) — skipped outbound scan for safety (RFC 1918/5737/loopback/link-local).",
        )
    return False, None


def _is_ip_address(host: str) -> bool:
    clean = host.strip("[]")
    try:
        ipaddress.ip_address(clean)
        return True
    except ValueError:
        return False


def _strip_userinfo(netloc: str) -> str:
    return netloc.rsplit("@", 1)[-1]


def _host_without_port(netloc: str) -> str:
    clean = _strip_userinfo(netloc).lower()
    if clean.startswith("["):
        end = clean.find("]")
        return clean[1:end] if end != -1 else clean.strip("[]")
    return clean.split(":", 1)[0].rstrip(".")


def _registrable_domain(hostname: str) -> str:
    host = hostname.lower().rstrip(".")
    if not host or _is_ip_address(host):
        return host
    labels = host.split(".")
    if len(labels) <= 2:
        return host
    last_two = ".".join(labels[-2:])
    if last_two in _TWO_LABEL_SUFFIXES and len(labels) >= 3:
        return ".".join(labels[-3:])
    return last_two


def _extract_tld(netloc: str, hostname: str) -> str:
    """Extract lowercase single-label TLD matching the saved TargetEncoder format."""
    if _is_ip_address(hostname):
        clean = hostname.strip("[]")
        if "." in clean:
            # IPv4 last octet (matches saved TargetEncoder categories like '100', '126:8080')
            host_port = _strip_userinfo(netloc).lower()
            return host_port.split(".")[-1]
        return clean.split(":")[-1]
    host_port = _strip_userinfo(netloc).lower().rstrip(".")
    # Remove default port if present already; keep non-default port matching dataset style if present
    return host_port.split(".")[-1] if "." in host_port else host_port


def _count_subdomains(hostname: str) -> int:
    if _is_ip_address(hostname):
        return 0
    labels = [lbl for lbl in hostname.lower().rstrip(".").split(".") if lbl]
    if len(labels) <= 2:
        return 0
    last_two = ".".join(labels[-2:])
    if last_two in _TWO_LABEL_SUFFIXES:
        return max(0, len(labels) - 3)
    return max(0, len(labels) - 2)


def _domain_core_without_www_tld(hostname: str, tld_plain: str) -> str:
    core = hostname.lower().rstrip(".")
    if core.startswith("www."):
        core = core[4:]
    if not _is_ip_address(core) and tld_plain and core.endswith(f".{tld_plain}"):
        core = core[: -(len(tld_plain) + 1)]
    return core


def _char_continuation_rate(text: str) -> float:
    """Compute (longest alpha run + longest digit run + longest special run) / len."""
    if not text:
        return 0.0
    max_alpha = max((len(m) for m in re.findall(r"[A-Za-z]+", text)), default=0)
    max_digit = max((len(m) for m in re.findall(r"[0-9]+", text)), default=0)
    max_special = max((len(m) for m in re.findall(r"[^A-Za-z0-9]+", text)), default=0)
    return min(1.0, (max_alpha + max_digit + max_special) / len(text))


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _match_score(source: str, title: str) -> float:
    """Compute PhiUSIIL-style 0–100 similarity score between URL/domain text and page title."""
    src_tokens = [t.lower() for t in _TOKEN_RE.findall(source) if t and t.lower() != "www"]
    title_tokens = [t.lower() for t in _TOKEN_RE.findall(title) if t]
    if not src_tokens or not title_tokens:
        return 0.0

    src_joined = "".join(src_tokens)
    title_joined = "".join(title_tokens)
    if src_joined and src_joined in title_joined:
        return 100.0

    # Progressive character/token match (PhiUSIIL base-score formulation)
    title_set = set(title_tokens)
    base_len = len(src_joined)
    if base_len == 0:
        return 0.0

    matched_chars = 0.0
    for tok in src_tokens:
        if tok in title_set or (len(tok) >= 3 and tok in title_joined):
            matched_chars += len(tok)
        else:
            # Partial overlap with best title token prefix/substring
            best = 0
            for ttok in title_tokens:
                if len(tok) >= 3 and len(ttok) >= 3:
                    common = _longest_common_substring_len(tok, ttok)
                    if common >= 3 and common > best:
                        best = common
            matched_chars += best

    return round(min(100.0, (matched_chars / base_len) * 100.0), 6)


def _longest_common_substring_len(a: str, b: str) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for ch_a in a:
        curr = [0] * (len(b) + 1)
        for j, ch_b in enumerate(b, 1):
            if ch_a == ch_b:
                val = prev[j - 1] + 1
                curr[j] = val
                if val > best:
                    best = val
        prev = curr
    return best


def _has_sensitive_word(normalized_url: str, hostname: str) -> int:
    """Detect phishing-lure keywords and cross-domain brand impersonation.

    - Action/lure keywords (`SENSITIVE_URL_WORDS`) match anywhere in the URL.
    - Brand keywords (`BRAND_URL_WORDS`) only trigger if they appear in a
      subdomain/path/query/fragment OR inside a non-exact registrable domain
      label (e.g., `google-verify.xyz` or `evil.com/google`), avoiding false
      positives on a brand's own domain (e.g., `https://www.google.com`).
    """
    lower_url = normalized_url.lower()
    if any(word in lower_url for word in SENSITIVE_URL_WORDS):
        return 1

    parsed = urlparse(lower_url)
    reg_domain = _registrable_domain(hostname)
    reg_label = reg_domain.split(".", 1)[0] if reg_domain and not _is_ip_address(hostname) else ""
    subdomain = hostname[: -(len(reg_domain) + 1)] if (reg_domain and hostname.endswith(f".{reg_domain}")) else ""
    non_domain_parts = f"{subdomain} {parsed.path} {parsed.query} {parsed.fragment}"

    for brand in BRAND_URL_WORDS:
        if brand in non_domain_parts:
            return 1
        if reg_label and brand in reg_label and reg_label != brand:
            return 1
    return 0


def extract_url_features(normalized_url: str) -> dict[str, Any]:
    """Extract the 26 purely URL/lexical features (including TLD)."""
    parsed = urlparse(normalized_url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc
    host_no_user = _strip_userinfo(netloc).lower()
    hostname = _host_without_port(netloc)
    is_ip = int(_is_ip_address(hostname))

    tld = _extract_tld(netloc, hostname)
    tld_plain = hostname.split(".")[-1] if (not is_ip and "." in hostname) else ""

    # URL body without scheme:// and without .tld on the host segment
    # (matches verified LightGBM split thresholds for NoOfOtherSpecialCharsInURL & LetterRatioInURL)
    after_scheme = normalized_url.split("://", 1)[1] if "://" in normalized_url else normalized_url
    slash_idx = after_scheme.find("/")
    q_idx = after_scheme.find("?")
    h_idx = after_scheme.find("#")
    cut_candidates = [i for i in (slash_idx, q_idx, h_idx) if i != -1]
    split_at = min(cut_candidates) if cut_candidates else len(after_scheme)
    authority_part = after_scheme[:split_at]
    rest_part = after_scheme[split_at:]

    if not is_ip and tld_plain and authority_part.lower().endswith(f".{tld_plain}"):
        authority_body = authority_part[: -(len(tld_plain) + 1)]
    else:
        authority_body = authority_part
    url_body = authority_body + rest_part

    url_len = len(normalized_url)
    domain_len = len(host_no_user)
    domain_core = _domain_core_without_www_tld(hostname, tld_plain)

    obf_matches = _HEX_OBFUSCATION_RE.findall(normalized_url)
    n_obf = len(obf_matches)
    n_letters = sum(1 for c in url_body if c.isascii() and c.isalpha())
    n_digits = sum(1 for c in url_body if c.isascii() and c.isdigit())
    n_equals = normalized_url.count("=")
    n_qmark = normalized_url.count("?")
    n_amp = normalized_url.count("&")
    n_other_special = sum(
        1 for c in url_body if not (c.isascii() and c.isalnum()) and c not in ("=", "?", "&")
    )

    path_raw = parsed.path or ""
    if path_raw in ("", "/"):
        path_len = 0
        path_depth = 0
    else:
        path_len = len(path_raw)
        path_depth = len([seg for seg in path_raw.split("/") if seg])

    has_sensitive = _has_sensitive_word(normalized_url, hostname)

    return {
        "URLLength": url_len,
        "DomainLength": domain_len,
        "IsDomainIP": is_ip,
        "CharContinuationRate": round(_char_continuation_rate(domain_core), 6),
        "TLDLength": len(tld.split(":", 1)[0]) if ":" in tld else len(tld),
        "NoOfSubDomain": _count_subdomains(hostname),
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
        "DomainHyphens": hostname.count("-"),
        "DomainDigits": sum(1 for c in hostname if c.isascii() and c.isdigit()),
        "DomainEntropy": round(_shannon_entropy(host_no_user), 6),
        "HasSensitiveWord": has_sensitive,
        "TLD": tld,
    }


def _check_robots_txt(session: requests.Session, base_url: str) -> tuple[int | None, str | None]:
    """Check /robots.txt availability on target origin.

    Returns:
        (1 if valid robots.txt, 0 if confirmed absent/HTML, None if network failure), note
    """
    parsed = urlparse(base_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    try:
        resp = session.get(
            robots_url,
            timeout=(REQUEST_CONNECT_TIMEOUT, ROBOTS_TIMEOUT),
            allow_redirects=True,
            stream=True,
        )
        try:
            if resp.status_code == 200:
                chunk = b""
                for part in resp.iter_content(chunk_size=4096):
                    chunk += part
                    if len(chunk) >= 16384:
                        break
                text = chunk.decode(resp.encoding or "utf-8", errors="replace").strip()
                lower_head = text[:300].lower()
                if text and "<html" not in lower_head and "<!doctype html" not in lower_head:
                    return 1, None
                return 0, None
            if resp.status_code in (204, 403, 404, 405, 410):
                return 0, None
            return None, f"robots.txt returned unexpected HTTP {resp.status_code}."
        finally:
            resp.close()
    except RequestException as exc:
        return None, f"robots.txt check unavailable ({type(exc).__name__})."


def parse_html_features(
    html_text: str,
    page_url: str,
    *,
    is_https: int,
    robots_flag: int | None,
    has_url_redirect: int,
    has_self_redirect: int,
    before_strip_callback: Any | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Parse static HTML into page-content and derived engineered features.

    Never executes scripts or downloads external sub-resources.
    """
    parsed_page = urlparse(page_url)
    page_host = _host_without_port(parsed_page.netloc)
    page_reg_domain = _registrable_domain(page_host)
    page_tld_plain = page_host.split(".")[-1] if (not _is_ip_address(page_host) and "." in page_host) else ""
    domain_core = _domain_core_without_www_tld(page_host, page_tld_plain)
    url_body = page_url.split("://", 1)[1] if "://" in page_url else page_url

    lines = html_text.splitlines()
    line_of_code = len(lines)
    largest_line = max((len(line) for line in lines), default=0)

    soup = BeautifulSoup(html_text, "html.parser")

    # Title and similarity scores
    title_text = ""
    if soup.title and soup.title.string:
        title_text = soup.title.string.strip()
    elif soup.title:
        title_text = soup.title.get_text(" ", strip=True)
    has_title = int(bool(title_text))
    domain_title_score = _match_score(domain_core, title_text) if has_title else 0.0
    url_title_score = _match_score(url_body, title_text) if has_title else 0.0

    # Favicon link tag
    has_favicon = 0
    for link in soup.find_all("link"):
        rel = link.get("rel") or []
        rel_str = " ".join(rel).lower() if isinstance(rel, list) else str(rel).lower()
        if "icon" in rel_str and link.get("href"):
            has_favicon = 1
            break

    # Responsive viewport meta
    is_responsive = 0
    for meta in soup.find_all("meta"):
        name = str(meta.get("name", "")).lower()
        content = str(meta.get("content", "")).lower()
        if name == "viewport" and ("width=device-width" in content or "initial-scale" in content):
            is_responsive = 1
            break

    # Meta description
    has_description = 0
    for meta in soup.find_all("meta"):
        name = str(meta.get("name", "")).lower()
        prop = str(meta.get("property", "")).lower()
        content = str(meta.get("content", "")).strip()
        if (name == "description" or prop == "og:description") and content:
            has_description = 1
            break

    # Popups in scripts / inline HTML handlers
    script_texts = [s.get_text() for s in soup.find_all("script") if s.get_text()]
    no_of_popup = sum(len(_POPUP_RE.findall(txt)) for txt in script_texts)
    # Also scan inline event handlers (onclick, onload, etc.)
    for tag in soup.find_all(True):
        for attr, val in tag.attrs.items():
            if attr.lower().startswith("on") and isinstance(val, str):
                no_of_popup += len(_POPUP_RE.findall(val))

    no_of_iframe = len(soup.find_all("iframe"))

    # Forms & inputs
    has_external_form_submit = 0
    has_submit_button = 0
    has_hidden_fields = 0
    has_password_field = 0

    for form in soup.find_all("form"):
        action = str(form.get("action") or "").strip()
        if action and not action.startswith("#") and not _JS_VOID_RE.match(action):
            abs_action = urljoin(page_url, action)
            ap = urlparse(abs_action)
            if ap.scheme in ("http", "https") and ap.netloc:
                act_domain = _registrable_domain(_host_without_port(ap.netloc))
                if act_domain and act_domain != page_reg_domain:
                    has_external_form_submit = 1
        if form.find("button"):
            has_submit_button = 1

    for inp in soup.find_all("input"):
        inp_type = str(inp.get("type") or "").lower().strip()
        if inp_type == "submit":
            has_submit_button = 1
        elif inp_type == "hidden":
            has_hidden_fields = 1
        elif inp_type == "password":
            has_password_field = 1

    if not has_submit_button:
        for btn in soup.find_all("button"):
            if str(btn.get("type") or "").lower().strip() == "submit":
                has_submit_button = 1
                break

    # Resource counts and anchor link graph analysis (counted BEFORE extracting script/style tags)
    no_of_image = len(soup.find_all("img"))
    no_of_css = sum(
        1
        for link in soup.find_all("link")
        if "stylesheet" in (" ".join(link.get("rel") or []).lower())
    ) + len(soup.find_all("style"))
    no_of_js = len(soup.find_all("script"))

    no_of_self_ref = 0
    no_of_empty_ref = 0
    no_of_external_ref = 0
    has_social_net = 0

    for a_tag in soup.find_all("a"):
        href = a_tag.get("href")
        if href is None:
            no_of_empty_ref += 1
            continue
        href_str = str(href).strip()
        if not href_str or href_str == "#" or href_str.startswith("#") or _JS_VOID_RE.match(href_str):
            no_of_empty_ref += 1
            continue
        lower_href = href_str.lower()
        if lower_href.startswith(("mailto:", "tel:", "sms:", "data:")):
            continue

        abs_href = urljoin(page_url, href_str)
        hp = urlparse(abs_href)
        if hp.scheme not in ("http", "https") or not hp.netloc:
            no_of_empty_ref += 1
            continue

        link_host = _host_without_port(hp.netloc)
        link_reg = _registrable_domain(link_host)

        if any(link_host == sd or link_host.endswith(f".{sd}") for sd in SOCIAL_DOMAINS):
            has_social_net = 1

        if link_reg == page_reg_domain:
            no_of_self_ref += 1
        else:
            no_of_external_ref += 1

    if before_strip_callback is not None:
        before_strip_callback(soup, has_password_field, has_external_form_submit, title_text or None)

    # Visible text & keyword indicators
    for tag in soup(["script", "style", "noscript"]):
        tag.extract()
    visible_text = soup.get_text(" ", strip=True)
    bank_flag = int(bool(_BANK_RE.search(visible_text)))
    pay_flag = int(bool(_PAY_RE.search(visible_text)))
    crypto_flag = int(bool(_CRYPTO_RE.search(visible_text)))
    has_copyright = int(bool(_COPYRIGHT_RE.search(visible_text) or _COPYRIGHT_RE.search(html_text)))

    total_refs = no_of_self_ref + no_of_external_ref
    external_ref_ratio = round(no_of_external_ref / (total_refs + 1), 6)
    empty_ref_ratio = round(no_of_empty_ref / (total_refs + no_of_empty_ref + 1), 6)
    resource_count = no_of_image + no_of_css + no_of_js
    password_no_copyright = int(has_password_field == 1 and has_copyright == 0)

    trust_signals: int | None
    if robots_flag is None:
        trust_signals = None
    else:
        trust_signals = (
            int(is_https)
            + int(has_favicon)
            + int(robots_flag)
            + int(is_responsive)
            + int(has_description)
            + int(has_copyright)
        )

    parsed_features: dict[str, Any] = {
        "LineOfCode": line_of_code,
        "LargestLineLength": largest_line,
        "HasTitle": has_title,
        "DomainTitleMatchScore": domain_title_score,
        "URLTitleMatchScore": url_title_score,
        "HasFavicon": has_favicon,
        "Robots": robots_flag,
        "IsResponsive": is_responsive,
        "NoOfURLRedirect": has_url_redirect,
        "NoOfSelfRedirect": has_self_redirect,
        "HasDescription": has_description,
        "NoOfPopup": no_of_popup,
        "NoOfiFrame": no_of_iframe,
        "HasExternalFormSubmit": has_external_form_submit,
        "HasSocialNet": has_social_net,
        "HasSubmitButton": has_submit_button,
        "HasHiddenFields": has_hidden_fields,
        "HasPasswordField": has_password_field,
        "Bank": bank_flag,
        "Pay": pay_flag,
        "Crypto": crypto_flag,
        "HasCopyrightInfo": has_copyright,
        "NoOfImage": no_of_image,
        "NoOfCSS": no_of_css,
        "NoOfJS": no_of_js,
        "NoOfSelfRef": no_of_self_ref,
        "NoOfEmptyRef": no_of_empty_ref,
        "NoOfExternalRef": no_of_external_ref,
        "TotalRefs": total_refs,
        "ExternalRefRatio": external_ref_ratio,
        "EmptyRefRatio": empty_ref_ratio,
        "ResourceCount": resource_count,
        "TrustSignals": trust_signals,
        "PasswordNoCopyright": password_no_copyright,
    }
    return parsed_features, (title_text or None)


def _init_empty_feature_dict(expected_features: list[str]) -> dict[str, Any]:
    return {feat: None for feat in expected_features}


def _verify_domain_dns(hostname: str, timeout: float = 4.0) -> tuple[str, str | None]:
    """Check whether a domain exists via explicit DNS NXDOMAIN (RCODE 3).

    Returns one of:
    - ("skip", None): IP literal or dnspython unavailable (never guess NXDOMAIN from socket errno).
    - ("ok", None): Domain resolved with at least one A or AAAA record.
    - ("nxdomain", msg): Authoritative DNS explicitly returned NXDOMAIN (RCODE 3).
    - ("dns_no_answer", msg): Domain exists in DNS, but has no A/AAAA records.
    - ("timeout", msg): DNS lookup timed out.
    - ("connection_error", msg): SERVFAIL, REFUSED, NoNameservers, or other DNS error.
    """
    clean = hostname.strip("[]").lower().rstrip(".")
    if not clean or clean == "localhost" or _is_ip_address(clean):
        return "skip", None

    try:
        ascii_host = clean.encode("idna").decode("ascii")
    except UnicodeError as exc:
        return "connection_error", f"Invalid internationalized domain name '{hostname}': {exc}"

    try:
        import dns.exception
        import dns.resolver
    except ImportError:
        return "skip", None

    try:
        resolver = dns.resolver.Resolver(configure=True)
    except dns.exception.DNSException as exc:
        return "connection_error", f"DNS resolver configuration error for '{hostname}': {exc}"

    resolver.timeout = min(2.5, timeout)
    resolver.lifetime = timeout

    try:
        resolver.resolve(ascii_host, "A", lifetime=timeout)
        return "ok", None
    except dns.resolver.NXDOMAIN:
        return "nxdomain", f"DNS returned NXDOMAIN (RCODE 3): domain '{hostname}' does not exist."
    except dns.resolver.NoAnswer:
        try:
            resolver.resolve(ascii_host, "AAAA", lifetime=timeout)
            return "ok", None
        except dns.resolver.NXDOMAIN:
            return "nxdomain", f"DNS returned NXDOMAIN (RCODE 3): domain '{hostname}' does not exist."
        except dns.resolver.NoAnswer:
            return "dns_no_answer", f"DNS resolved domain '{hostname}', but no A or AAAA records exist."
        except (dns.resolver.LifetimeTimeout, dns.exception.Timeout):
            return "timeout", f"DNS lookup for '{hostname}' timed out after {timeout:.1f}s."
        except dns.resolver.NoNameservers as exc:
            return "connection_error", f"DNS nameserver error (SERVFAIL/REFUSED/unreachable) for '{hostname}': {exc}"
        except dns.exception.DNSException as exc:
            return "connection_error", f"DNS lookup failed for '{hostname}': {exc}"
    except (dns.resolver.LifetimeTimeout, dns.exception.Timeout):
        return "timeout", f"DNS lookup for '{hostname}' timed out after {timeout:.1f}s."
    except dns.resolver.NoNameservers as exc:
        return "connection_error", f"DNS nameserver error (SERVFAIL/REFUSED/unreachable) for '{hostname}': {exc}"
    except dns.exception.DNSException as exc:
        return "connection_error", f"DNS lookup failed for '{hostname}': {exc}"


def extract_live_features(
    raw_url: str,
    expected_features: list[str],
    *,
    fetch_live: bool = True,
    session: requests.Session | None = None,
    store_raw_html: bool = False,
) -> ExtractionResult:
    """Validate URL, optionally fetch live HTML + robots.txt, and extract all 60 features.

    Any feature that cannot be genuinely measured stays `None` and is listed in
    `ExtractionResult.missing_features` — zero fabricated fallback values.
    """
    t0 = time.perf_counter()
    normalized_url, notes = validate_and_normalize_url(raw_url)

    features = _init_empty_feature_dict(expected_features)
    url_feats = extract_url_features(normalized_url)
    for k, v in url_feats.items():
        if k in features:
            features[k] = v

    if not fetch_live:
        missing = [f for f in expected_features if features.get(f) is None]
        notes.append("Live page fetch disabled by user — HTML/robots/redirect features left unavailable.")
        return ExtractionResult(
            input_url=raw_url,
            normalized_url=normalized_url,
            final_url=None,
            features=features,
            fetch_status="url_only",
            http_status=None,
            content_type=None,
            page_title=None,
            redirect_chain=[],
            missing_features=missing,
            notes=notes,
            error_message=None,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )

    # Guard against reserved / private / loopback / TEST-NET IP addresses before issuing network I/O
    parsed_norm = urlparse(normalized_url)
    norm_host = _host_without_port(parsed_norm.netloc)
    is_blocked, block_reason = _is_non_global_ip(norm_host)
    if is_blocked:
        missing = [f for f in expected_features if features.get(f) is None]
        notes.append(block_reason or "Non-global IP blocked.")
        return ExtractionResult(
            input_url=raw_url,
            normalized_url=normalized_url,
            final_url=None,
            features=features,
            fetch_status="reserved_ip",
            http_status=None,
            content_type=None,
            page_title=None,
            redirect_chain=[],
            missing_features=missing,
            notes=notes,
            error_message=block_reason,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )

    own_session = session is None
    if own_session:
        dns_status, dns_msg = _verify_domain_dns(norm_host)
        if dns_status in ("nxdomain", "timeout", "dns_no_answer", "connection_error"):
            missing = [f for f in expected_features if features.get(f) is None]
            if dns_msg:
                notes.append(dns_msg + " HTML features left unavailable.")
            return ExtractionResult(
                input_url=raw_url,
                normalized_url=normalized_url,
                final_url=None,
                features=features,
                fetch_status=dns_status,
                http_status=None,
                content_type=None,
                page_title=None,
                redirect_chain=[],
                missing_features=missing,
                notes=notes,
                error_message=dns_msg,
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

    sess = session or requests.Session()
    sess.max_redirects = MAX_REDIRECTS
    sess.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    })

    fetch_status = "ok"
    http_status: int | None = None
    content_type: str | None = None
    final_url: str | None = None
    page_title: str | None = None
    redirect_chain: list[str] = []
    error_message: str | None = None
    bytes_read = 0
    captured_html: str | None = None

    try:
        resp = sess.get(
            normalized_url,
            timeout=(REQUEST_CONNECT_TIMEOUT, REQUEST_READ_TIMEOUT),
            allow_redirects=True,
            stream=True,
            verify=True,
        )
        try:
            http_status = int(resp.status_code)
            final_url = str(resp.url)
            content_type = resp.headers.get("Content-Type", "")
            redirect_chain = [str(r.url) for r in resp.history] + [final_url]

            # Evaluate redirects across registrable domains
            orig_reg = _registrable_domain(_host_without_port(urlparse(normalized_url).netloc))
            has_url_redirect = 0
            has_self_redirect = 0
            if resp.history:
                for step_url in redirect_chain[1:]:
                    step_reg = _registrable_domain(_host_without_port(urlparse(step_url).netloc))
                    if step_reg and step_reg != orig_reg:
                        has_url_redirect = 1
                    else:
                        has_self_redirect = 1

            if "NoOfURLRedirect" in features:
                features["NoOfURLRedirect"] = has_url_redirect
            if "NoOfSelfRedirect" in features:
                features["NoOfSelfRedirect"] = has_self_redirect

            if http_status >= 400:
                fetch_status = "http_error"
                error_message = (
                    f"Server returned HTTP {http_status}. HTML features were left unavailable "
                    f"rather than parsing an error or bot-challenge page."
                )
                notes.append(error_message)
            elif content_type and not any(
                ct in content_type.lower() for ct in ("text/html", "application/xhtml+xml", "text/plain")
            ):
                fetch_status = "non_html"
                error_message = f"Non-HTML Content-Type received ('{content_type}'); HTML parsing skipped."
                notes.append(error_message)
            else:
                chunks: list[bytes] = []
                truncated = False
                for chunk in resp.iter_content(chunk_size=16384):
                    if not chunk:
                        continue
                    bytes_read += len(chunk)
                    if bytes_read > MAX_HTML_BYTES:
                        truncated = True
                        break
                    chunks.append(chunk)
                raw_bytes = b"".join(chunks)
                encoding = resp.encoding or resp.apparent_encoding or "utf-8"
                html_text = raw_bytes.decode(encoding, errors="replace")
                if store_raw_html:
                    captured_html = html_text
                if truncated:
                    notes.append(f"HTML response exceeded {MAX_HTML_BYTES // (1024 * 1024)} MB cap and was truncated.")

                robots_flag, robots_note = _check_robots_txt(sess, final_url)
                if robots_note:
                    notes.append(robots_note)

                html_feats, page_title = parse_html_features(
                    html_text,
                    final_url,
                    is_https=int(features.get("IsHTTPS", 0)),
                    robots_flag=robots_flag,
                    has_url_redirect=has_url_redirect,
                    has_self_redirect=has_self_redirect,
                )
                for k, v in html_feats.items():
                    if k in features:
                        features[k] = v

                if final_url != normalized_url:
                    notes.append(f"Redirected to final URL: {final_url}")
        finally:
            resp.close()

    except SSLError as exc:
        fetch_status = "ssl_error"
        error_message = f"TLS/SSL certificate verification failed: {exc}"
        notes.append(error_message + " (TLS verification was NOT bypassed; HTML features left unavailable.)")
    except Timeout:
        fetch_status = "timeout"
        error_message = (
            f"Connection or read timed out after {REQUEST_CONNECT_TIMEOUT:.0f}s/"
            f"{REQUEST_READ_TIMEOUT:.0f}s."
        )
        notes.append(error_message + " HTML features left unavailable.")
    except TooManyRedirects:
        fetch_status = "redirect_error"
        error_message = f"Exceeded maximum redirect limit ({MAX_REDIRECTS})."
        notes.append(error_message)
    except InvalidURL as exc:
        fetch_status = "fetch_error"
        error_message = f"Invalid URL rejected by HTTP client: {exc}"
        notes.append(error_message)
    except ReqConnectionError as exc:
        fetch_status = "connection_error"
        error_message = f"Could not connect to host (DNS/network error): {exc}"
        notes.append(error_message + " HTML features left unavailable.")
    except RequestException as exc:
        fetch_status = "fetch_error"
        error_message = f"HTTP request failed: {exc}"
        notes.append(error_message)
    finally:
        if own_session:
            sess.close()

    # Double-check all missing features (None)
    missing = [f for f in expected_features if features.get(f) is None]

    # Consistency check: if HTML fetch succeeded partially and only robots.txt failed, keep status ok with note
    duration_ms = int((time.perf_counter() - t0) * 1000)

    return ExtractionResult(
        input_url=raw_url,
        normalized_url=normalized_url,
        final_url=final_url,
        features=features,
        fetch_status=fetch_status,
        http_status=http_status,
        content_type=content_type,
        page_title=page_title,
        redirect_chain=redirect_chain,
        missing_features=missing,
        notes=notes,
        error_message=error_message,
        duration_ms=duration_ms,
        html_bytes_read=bytes_read,
        raw_html=captured_html,
    )
