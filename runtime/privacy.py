"""File exclusions shared by discovery, retrieval and interactive tools."""

from __future__ import annotations

import re
from pathlib import Path

# Never read, never index: this is credential material.
SECRET_PATTERNS = (
    re.compile(r"/\.ssh/(?!known_hosts|config$)"),
    re.compile(r"/\.gnupg/"),
    re.compile(r"/\.aws/credentials"),
    re.compile(r"/\.config/gcloud/"),
    re.compile(r"/\.docker/config\.json"),
    re.compile(r"/\.netrc$"),
    re.compile(r"/\.kube/config$"),
    re.compile(r"/etc/(shadow|gshadow|sudoers)"),
    re.compile(r"\.(pem|key|p12|pfx|keystore|jks)$"),
    re.compile(r"(^|/)(id_rsa|id_ed25519|id_ecdsa|id_dsa)(\.pub)?$"),
    re.compile(r"(^|/)(?:\.env(?:\..*)?|kaggle\.json)$", re.I),
    re.compile(r"(^|/)\.hidden(?:/|$)"),
    re.compile(r"(secrets?|credentials?|token)[-_.]?(yaml|yml|json|toml|ini)$", re.IGNORECASE),
)


def is_secret_path(path: str | Path, *, resolve: bool = True) -> bool:
    """True for files that hold credentials rather than information."""
    def matches(value):
        return any(pattern.search(str(value)) for pattern in SECRET_PATTERNS)
    if matches(path):
        return True
    if not resolve:
        return False
    try:
        resolved = Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        return True
    return matches(resolved)
