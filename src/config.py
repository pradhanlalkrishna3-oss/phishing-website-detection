"""Central configuration and constants for PhishShield-X."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "phishing_model.joblib"  # Preserved Model V1 baseline
MODEL_V2_PATH = BASE_DIR / "models" / "phishing_model_v2.joblib"  # Preserved Model V2
MODEL_V2_1_PATH = BASE_DIR / "models" / "phishing_model_v2_1.joblib"  # Default Model V2.1
MODEL_V3_PATH = BASE_DIR / "models" / "phishing_model_v3.joblib"  # Selectable Model V3 (Modern Web)
V2_REPORT_PATH = BASE_DIR / "models" / "v2_evaluation_report.json"
V2_1_REPORT_PATH = BASE_DIR / "models" / "v2_1_evaluation_report.json"
V3_REPORT_PATH = BASE_DIR / "models" / "v3_evaluation_report.json"
DATA_DIR = BASE_DIR / "data"
HISTORY_DB_PATH = DATA_DIR / "scan_history.db"

APP_NAME = "PhishShield-X"
APP_TAGLINE = "Intelligent Multi-Feature Phishing Website Detection & Risk Assessment System"
APP_VERSION = "1.0.0"

# HTTP fetching defaults for live URL analysis
REQUEST_CONNECT_TIMEOUT = 5.0
REQUEST_READ_TIMEOUT = 10.0
ROBOTS_TIMEOUT = 4.0
MAX_HTML_BYTES = 5 * 1024 * 1024  # 5 MB safety cap
MAX_REDIRECTS = 10
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36 PhishShield-X/1.0"
)

# Risk bands mapped to calibrated 0-100 risk score (50 = saved model threshold)
RISK_LEVELS = [
    (0, 29, "Low", "#10b981"),
    (30, 49, "Guarded", "#38bdf8"),
    (50, 69, "Medium", "#f59e0b"),
    (70, 84, "High", "#f97316"),
    (85, 100, "Critical", "#ef4444"),
]

# Feature category groupings matching the 60 saved pipeline features
URL_LEXICAL_FEATURES = [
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
]

HTML_CONTENT_FEATURES = [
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
]

ENGINEERED_FEATURES = [
    "TotalRefs",
    "ExternalRefRatio",
    "EmptyRefRatio",
    "ResourceCount",
    "TrustSignals",
    "PasswordNoCopyright",
]

# Short human-readable descriptions for extracted features shown in the dashboard
FEATURE_DESCRIPTIONS = {
    "URLLength": "Total character length of the normalized URL.",
    "DomainLength": "Character length of the hostname (without scheme/path).",
    "IsDomainIP": "1 if the host is an IPv4/IPv6 address instead of a domain name.",
    "CharContinuationRate": "Longest consecutive letter/digit/special run ratio in the domain core.",
    "TLDLength": "Character length of the top-level domain suffix.",
    "NoOfSubDomain": "Count of subdomain labels preceding the registrable domain.",
    "HasObfuscation": "1 if percent-encoded (%XX) obfuscation appears in the URL.",
    "NoOfObfuscatedChar": "Number of percent-encoded (%XX) sequences in the URL.",
    "ObfuscationRatio": "Ratio of obfuscated sequences to total URL length.",
    "NoOfLettersInURL": "Count of ASCII letters in URL body (excluding scheme and TLD).",
    "LetterRatioInURL": "NoOfLettersInURL divided by URLLength.",
    "NoOfDegitsInURL": "Count of ASCII digits in URL body (dataset spelling preserved).",
    "DegitRatioInURL": "NoOfDegitsInURL divided by URLLength.",
    "NoOfEqualsInURL": "Count of '=' characters in the URL.",
    "NoOfQMarkInURL": "Count of '?' characters in the URL.",
    "NoOfAmpersandInURL": "Count of '&' characters in the URL.",
    "NoOfOtherSpecialCharsInURL": "Count of other punctuation characters in URL body.",
    "SpacialCharRatioInURL": "NoOfOtherSpecialCharsInURL divided by URLLength.",
    "IsHTTPS": "1 if the URL uses HTTPS, 0 for HTTP.",
    "PathLength": "Character length of the URL path (0 for bare root homepage).",
    "PathDepth": "Number of non-empty path segments.",
    "DomainHyphens": "Count of '-' characters in the hostname.",
    "DomainDigits": "Count of digit characters in the hostname.",
    "DomainEntropy": "Shannon entropy (bits/char) of the hostname.",
    "HasSensitiveWord": "1 if phishing-sensitive keywords appear in the URL.",
    "LineOfCode": "Total number of lines in the fetched HTML document.",
    "LargestLineLength": "Length of the longest single line in the HTML.",
    "HasTitle": "1 if the page defines a non-empty <title> element.",
    "DomainTitleMatchScore": "Token/character match score (0–100) between domain and page title.",
    "URLTitleMatchScore": "Token/character match score (0–100) between URL body and page title.",
    "HasFavicon": "1 if a favicon <link> tag is declared in the HTML.",
    "Robots": "1 if /robots.txt is reachable with non-empty text (HTTP 200).",
    "IsResponsive": "1 if a responsive viewport <meta> tag is present.",
    "NoOfURLRedirect": "1 if HTTP redirects crossed to a different domain.",
    "NoOfSelfRedirect": "1 if HTTP redirects stayed within the same domain.",
    "HasDescription": "1 if a non-empty meta description tag exists.",
    "NoOfPopup": "Count of popup/dialog JS calls (window.open, alert, confirm, prompt).",
    "NoOfiFrame": "Count of <iframe> elements in the HTML.",
    "HasExternalFormSubmit": "1 if any <form action> posts to a different domain.",
    "HasSocialNet": "1 if outbound links point to major social networks.",
    "HasSubmitButton": "1 if a form submit control is present.",
    "HasHiddenFields": "1 if <input type='hidden'> fields exist.",
    "HasPasswordField": "1 if <input type='password'> fields exist.",
    "Bank": "1 if banking-related terms appear in page text.",
    "Pay": "1 if payment-related terms appear in page text.",
    "Crypto": "1 if cryptocurrency-related terms appear in page text.",
    "HasCopyrightInfo": "1 if copyright notices (©, copyright, all rights reserved) appear.",
    "NoOfImage": "Count of <img> elements.",
    "NoOfCSS": "Count of stylesheet <link> and <style> elements.",
    "NoOfJS": "Count of <script> elements.",
    "NoOfSelfRef": "Count of <a> links pointing to the same domain or relative path.",
    "NoOfEmptyRef": "Count of empty, missing, '#', or javascript:void links.",
    "NoOfExternalRef": "Count of <a> links pointing to external domains.",
    "TotalRefs": "NoOfSelfRef + NoOfExternalRef.",
    "ExternalRefRatio": "NoOfExternalRef / (TotalRefs + 1).",
    "EmptyRefRatio": "NoOfEmptyRef / (TotalRefs + NoOfEmptyRef + 1).",
    "ResourceCount": "NoOfImage + NoOfCSS + NoOfJS.",
    "TrustSignals": "Sum of IsHTTPS, HasFavicon, Robots, IsResponsive, HasDescription, HasCopyrightInfo.",
    "PasswordNoCopyright": "1 if page has a password field without copyright info.",
    "PageTrustSignals": "Sum of IsHTTPS, HasFavicon, IsResponsive, HasDescription, HasCopyrightInfo (0–5, robots-independent).",
    "InsecurePasswordOrForm": "1 if IsHTTPS == 0 AND (HasPasswordField, HasExternalFormSubmit, Pay, or Bank == 1).",
    "HasSuspiciousCMSPath": "1 if path runs scripts inside risky CMS/static asset directories (e.g., /wp-includes/, /css/, /tmp/).",
    "HasDynamicScriptInAssetDir": "1 if dynamic script (.php/.asp/.cgi) sits inside generic asset, hex/numeric, or phishing-kit paths.",
    "BrandInPathMismatch": "1 if a high-value brand token appears in the URL path on an unrelated registrable domain.",
    "PathCredentialKeyword": "1 if path matches credential/lure tokens (card.php, login.php, webscr, otp, kyc, wallet, etc.).",
    "HasOpenRedirectParam": "1 if query redirect key (url, q, next, redirect, etc.) points to an external domain.",
    "DomainBrandTyposquatScore": "0–100 homoglyph/edit-distance/consonant-skeleton similarity against high-value brands (excl. exact match).",
    "TitleHostBrandMismatch": "1 if HTML <title> mentions a major brand that does not match the page's registrable domain.",
    "HasMetaRefreshExternal": "1 if <meta http-equiv='refresh'> redirects to a different registrable domain.",
    "HasObfuscatedJS": "1 if inline <script> uses classic obfuscation calls (eval, unescape, atob, String.fromCharCode).",
    "PasswordExternalForm": "1 if page has both a password input and a form submitting to an external domain.",
    "ExternalAssetRatio": "Fraction of <img>, stylesheet <link>, and <script src> assets loaded from external domains.",
    "CrossDomainLinkSkew": "1 if page has a password field and >50% of <a> links point to a single external domain (>=3 links).",
    "TLD": "Lowercase top-level domain fed into the saved TargetEncoder.",
}

# Exact column names matching the dataset/model schema
SENSITIVE_URL_WORDS = (
    "login", "signin", "sign-in", "log-in", "verify", "verification",
    "account", "update", "secure", "security", "confirm", "password",
    "credential", "billing", "invoice", "support", "suspended", "unlock",
    "webscr", "alert", "wallet", "banking", "recover", "reset", "auth",
    "authenticate", "token", "otp", "kyc", "refund", "claim", "bonus",
)

# Brand keywords only indicate impersonation when used OUTSIDE the brand's own
# registrable domain label (e.g., in subdomains, paths, queries, or lookalike
# domains like google-verify.xyz or paypal.evil.com).
BRAND_URL_WORDS = (
    "paypal", "amazon", "apple", "microsoft", "google", "netflix", "ebay",
)

SOCIAL_DOMAINS = (
    "facebook.com", "twitter.com", "x.com", "instagram.com", "linkedin.com",
    "youtube.com", "pinterest.com", "github.com", "tiktok.com", "reddit.com",
    "t.me", "telegram.me", "whatsapp.com", "discord.com", "discord.gg",
    "medium.com", "snapchat.com", "vimeo.com", "tumblr.com",
)
