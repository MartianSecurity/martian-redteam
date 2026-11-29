"""Small, dependency-free reporting boundary shared by both SDK modules."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import stat
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import SecretStr

_SECRETS = (
    "MARTIAN_API_TOKEN",
    "MARTIAN_API_KEY",
    "MARTIAN_REDTEAM_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_BEARER_TOKEN_BEDROCK",
)


@dataclass(frozen=True)
class RedactionPolicy:
    """Small private report context; never retain a client or mutate credentials."""

    _secrets: tuple[SecretStr, ...] = field(default=(), repr=False)

    @classmethod
    def from_secrets(cls, *values: str | SecretStr) -> RedactionPolicy:
        return cls(tuple(SecretStr(v.get_secret_value() if isinstance(v, SecretStr) else v) for v in values if v))

    def combine(self, other: RedactionPolicy) -> RedactionPolicy:
        return RedactionPolicy((*self._secrets, *other._secrets))


REDACTION: ContextVar[RedactionPolicy | None] = ContextVar("martian_redaction", default=None)


def private_key_file(path: Path) -> bytes:
    """Read or atomically create an owner-only 32-byte key in an application-owned folder."""
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as temp:
            candidate = Path(temp) / "key"
            with open(os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
                handle.write(secrets.token_bytes(32))
                handle.flush()
                os.fsync(handle.fileno())
            with suppress(FileExistsError):
                os.link(candidate, path)
    named = path.lstat()
    if not stat.S_ISREG(named.st_mode):
        raise ValueError("The private key must be an owner-only regular file")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with open(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not os.path.samestat(named, info) or (
            os.name == "posix" and (info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077)
        ):
            raise ValueError("The private key must be an owner-only regular file")
        key = handle.read(33)
    if len(key) != 32:
        raise ValueError("The private key must be 32 bytes")
    return key


def redact_credential_text(text: str, credentials: tuple[str, ...]) -> str:
    for credential in credentials:
        text = text.replace(credential, "[redacted]")
    return text


def redact_credentials(value: Any, credentials: tuple[str, ...]) -> Any:
    """Remove resolved credentials from returned JSON, including keys and metadata."""
    if not credentials:
        return value
    if isinstance(value, str):
        return redact_credential_text(value, credentials)
    if isinstance(value, list):
        return [redact_credentials(item, credentials) for item in value]
    if isinstance(value, dict):
        return {
            redact_credentials(key, credentials): redact_credentials(item, credentials) for key, item in value.items()
        }
    return value


def safe_text(value: object, *, policy: RedactionPolicy | None = None) -> str:
    text = str(value).replace("\x00", "").encode("utf-8", "replace").decode("utf-8")
    for name in _SECRETS:
        secret = os.environ.get(name, "")
        if secret:
            text = text.replace(secret, "[redacted]")
    active = REDACTION.get() or RedactionPolicy()
    if policy is not None:
        active = active.combine(policy)
    for hidden in active._secrets:
        if secret := hidden.get_secret_value():
            text = text.replace(secret, "[redacted]")
    return re.sub(r"(?i)(bearer\s+|(?:api[_-]?key|token|password)\s*[=:]\s*)[^\s,;]+", r"\1[redacted]", text)


def redact_data(value: Any, *, policy: RedactionPolicy) -> Any:
    """Scrub report metadata as well as bodies without serializing private context."""
    if isinstance(value, str):
        return safe_text(value, policy=policy)
    if isinstance(value, list):
        return [redact_data(item, policy=policy) for item in value]
    if isinstance(value, dict):
        return {key: redact_data(item, policy=policy) for key, item in value.items()}
    return value


def report_text(
    value: str, *, include_content: bool = False, redact_env: str = "", policy: RedactionPolicy | None = None
) -> str:
    """Target content is opt-in. Legacy explicit redaction always takes precedence."""
    text = safe_text(value, policy=policy)
    include = include_content or os.environ.get("MARTIAN_REPORT_INCLUDE_CONTENT") == "1"
    if text and (not include or (redact_env and os.environ.get(redact_env) == "1")):
        return "sha256:" + hashlib.sha256(text.encode()).hexdigest()[:16]
    return text
