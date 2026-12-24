"""Replace personal data in training text: emails, public IPv4 addresses and well-known secret-key formats."""
from __future__ import annotations

import ipaddress
import re

EMAIL_TOKEN = "<EMAIL>"
IP_TOKEN = "<IP>"
KEY_TOKEN = "<KEY>"

# The look-behinds stop a match from starting inside a longer word or number, keeping each scan linear.
_EMAIL = re.compile(r"(?<![\w.%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")
_IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?!\w)(?!\.\d)")
# A dotted quad right after "...Version" or a standalone "ver" (AssemblyVersion("1.0.0.0"), <Version>, ver=)
# is a version number. Requiring \b before a bare "ver" keeps "server 8.8.8.8" an address.
_VERSION_CONTEXT = re.compile(r"(?i)(?:version|\bver)\W{0,3}$")
# Asset names such as "icon@2x.png" or "x@c.js" are not emails. Only asset-shaped names are spared:
# a scale suffix ("2x.png", "1.5x.webp"), or a single-dot name whose extension is NOT a real top-level
# domain. Country domains that double as extensions (.rs .py .md .sh) are never exempt, so
# "jovan@kompanija.rs" is still replaced.
_ASSET_SCALE = re.compile(r"\d+(?:\.\d+)?x\.[A-Za-z0-9]+")
_NON_TLD_EXTENSIONS = frozenset({
    "png", "jpg", "jpeg", "gif", "svg", "webp", "ico", "bmp", "js", "jsx", "mjs", "ts", "tsx", "rb",
    "java", "kt", "cpp", "hpp", "css", "scss", "less", "html", "htm", "json", "xml", "yml", "yaml",
    "txt", "php", "swift", "vue",
})
_BEFORE, _AFTER = r"(?<![A-Za-z0-9_])", r"(?![A-Za-z0-9_-])"
_KEY = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----"
    + "|" + _BEFORE + r"(?:AKIA|ASIA)[0-9A-Z]{16}" + _AFTER                        # AWS access key id
    + "|" + _BEFORE + r"gh[pousr]_[A-Za-z0-9]{36,}" + _AFTER                       # GitHub token
    + "|" + _BEFORE + r"github_pat_[A-Za-z0-9_]{50,}" + _AFTER                     # GitHub fine-grained token
    + "|" + _BEFORE + r"xox[abprs]-[A-Za-z0-9-]{10,}" + _AFTER                     # Slack token
    + "|" + _BEFORE + r"AIza[0-9A-Za-z_-]{35}" + _AFTER                            # Google API key
    + "|" + _BEFORE + r"sk-(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{32,}" + _AFTER        # OpenAI-style key
    + "|" + _BEFORE + r"hf_[A-Za-z0-9]{30,}" + _AFTER                              # Hugging Face token
    + "|" + _BEFORE + r"KGAT_[A-Za-z0-9]{20,}" + _AFTER,                           # Kaggle API token
    re.DOTALL,
)


def scrub_pii(text: str) -> tuple[str, dict[str, int]]:
    """Return ``text`` with emails, public IPv4 addresses and secret keys replaced, plus replacement counts.

    Private, loopback and reserved addresses (10.x, 127.0.0.1, 192.168.x, 0.0.0.0, ...) are kept because they
    identify no one and appear constantly in ordinary code and configuration.
    """
    replaced_emails: list[str] = []
    if "@" in text:
        text = _EMAIL.sub(lambda match: _email_to_token(match, replaced_emails), text)
    replaced_ips: list[str] = []
    if "." in text:
        text = _IPV4.sub(lambda match: _public_ip_to_token(match, replaced_ips), text)
    text, keys = _KEY.subn(KEY_TOKEN, text)
    return text, {"emails": len(replaced_emails), "ips": len(replaced_ips), "keys": keys}


def _email_to_token(match: re.Match[str], replaced: list[str]) -> str:
    domain = match.group().rsplit("@", 1)[1]
    is_scaled_asset = _ASSET_SCALE.fullmatch(domain) is not None
    is_file_name = domain.count(".") == 1 and domain.rsplit(".", 1)[1].lower() in _NON_TLD_EXTENSIONS
    if is_scaled_asset or is_file_name:
        return match.group()
    replaced.append(match.group())
    return EMAIL_TOKEN


def _public_ip_to_token(match: re.Match[str], replaced: list[str]) -> str:
    try:
        address = ipaddress.IPv4Address(match.group())
    except ValueError:  # an octet above 255, or leading zeros
        return match.group()
    preceding = match.string[max(0, match.start() - 16):match.start()]
    # Not personal: private/reserved ranges, x.y.z.0 network addresses, and version numbers.
    if not address.is_global or address.packed[-1] == 0 or _VERSION_CONTEXT.search(preceding):
        return match.group()
    replaced.append(match.group())
    return IP_TOKEN
