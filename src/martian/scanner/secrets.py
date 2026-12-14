"""Secrets in agent configuration, and keeping their values out of everything the scanner writes
(MartianSecurity/martian-notes#426).

Two ways of finding one:

- **By slot.** MCP server entries and agent settings have known places where a credential sits:
  an environment block (``env``, OpenCode's ``environment``), headers (``headers``, Codex's
  ``http_headers``), OAuth and auth settings, and a flag such as ``--api-key`` in the arguments.
  They are read from the parsers' ``mcp_server`` and ``settings`` artifacts (the entry as written,
  in every client's shape). A value there is a secret when it is hard-coded, not a placeholder, and
  either has a provider's shape, sits under a key that names a credential, or is long and random.
- **By shape.** Provider token formats (cloud keys, source host tokens, model provider keys,
  private key blocks) anywhere in a readable file.

A value written as a variable reference (``${GITHUB_TOKEN}``, ``$TOKEN``, ``${env:TOKEN}``,
``{env:TOKEN}``, ``%TOKEN%``, ``${input:token}``) is not a secret: it names one held elsewhere.

``Secret.value`` stays in memory for the length of a scan, to redact it. A finding shows the line
with the value replaced by ``⟦redacted: N characters⟧``, and ``Redactor`` removes every value the
scan found from every finding, reference and inventory field before anything is serialised, so no
secret reaches a report, the backend or an export.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from martian.scanner.artifacts import Artifact, ComponentKind, Scope

MIN_SECRET_CHARS = 8
"""A hard-coded value shorter than this under a credential key is not reported."""
MIN_RANDOM_CHARS = 20
MIN_RANDOM_ENTROPY = 3.5
"""A value under any environment or header key is reported when it is at least this long, this random
(bits per character) and either hexadecimal or a mix of upper case, lower case and digits, whatever
its key is called."""

PROVIDERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("GitHub token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{60,}\b")),
    ("GitLab token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    ("Slack token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    ("Slack webhook", re.compile(r"hooks\.slack\.com/services/T[A-Z0-9]+/B[A-Z0-9]+/[A-Za-z0-9]{20,}")),
    ("Anthropic key", re.compile(r"\bsk-ant-(?:api|admin|oat)\d{2}-[A-Za-z0-9_-]{40,}")),
    ("OpenAI key", re.compile(r"\bsk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{40,}")),
    ("OpenAI key", re.compile(r"\bsk-[A-Za-z0-9]{20}T3BlbkFJ[A-Za-z0-9]{20}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Stripe key", re.compile(r"\b(?:sk|rk)_live_[0-9A-Za-z]{24,}\b")),
    ("npm token", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z]{34}\b")),
    ("PyPI token", re.compile(r"\bpypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{50,}")),
    ("SendGrid key", re.compile(r"\bSG\.[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43}\b")),
)
"""Token formats with a fixed prefix and length, by provider."""

_KEY_BEGIN = re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED |PGP )?PRIVATE KEY(?: BLOCK)?-----")
_KEY_END = re.compile(r"-----END (?:RSA |EC |DSA |OPENSSH |ENCRYPTED |PGP )?PRIVATE KEY(?: BLOCK)?-----")
MAX_KEY_CHARS = 16384
"""A private key block is looked for this far after its BEGIN line, so the search stays linear."""
_SLOT_MAPS = ("env", "environment", "headers", "http_headers", "oauth", "auth", "authentication")
_SLOT_SCALARS = ("bearer_token", "bearerToken", "apiKey", "api_key", "token", "clientSecret", "client_secret")
_CREDENTIAL_KEY = re.compile(
    r"(?i)(?:token|secret|passw(?:or)?d|pwd|api[_-]?key|apikey|access[_-]?key|private[_-]?key|credential|"
    r"bearer|session|cookie|signing[_-]?key|authorization|auth$|^auth)"
)
_NOT_A_CREDENTIAL_KEY = re.compile(
    r"(?i)(?:_url|_uri|_path|_file|_dir|_env_var|_env|_host|_name|_type|_mode|_header|_id|_endpoint|_expires?|_ttl)$"
)
_ARG_FLAG = re.compile(
    r"(?i)^--?(?=[\w-]*(?:token|secret|password|passwd|api[_-]?key|apikey|access[_-]?key|auth))[\w-]*$"
)
_SUBSTITUTION = re.compile(
    r"\$\{[^}]{0,1024}\}|\$\([^)]{0,1024}\)|\$[A-Za-z_][A-Za-z0-9_]*|\{env:[^}]{0,1024}\}|\{file:[^}]{0,1024}\}"
    r"|%[A-Za-z_][A-Za-z0-9_]*%|\{\{[^}]{0,1024}\}\}|\$env:[A-Za-z_][A-Za-z0-9_]*"
)
_SCHEME = re.compile(r"(?i)^(?:bearer|basic|token|bot|apikey|api-key)\s+")
_PLACEHOLDER = re.compile(
    r"(?i)^<.*>$|^\[.*\]$|your[-_ ]|^x{3,}|x{6,}|changeme|change[-_]me|example|placeholder|dummy|sample|"
    r"replace[-_ ]?me|^todo|^fixme|^redacted|\.{3}|\*{3}|^none$|^null$|^true$|^false$|^test$|^secret$|^password$"
)
_URL_CREDENTIALS = re.compile(r"^[a-z][a-z0-9+.-]*://[^/\s:@]+:(?P<password>[^@\s/]+)@", re.I)


@dataclass(frozen=True)
class Secret:
    """A hard-coded secret: where it is, and its value, which is never serialised."""

    path: str
    line: int
    value: str = field(repr=False)
    provider: str | None = None
    """The provider whose token format it has, if any."""
    slot: tuple[str, ...] | None = None
    """For a secret found by slot: the keys that lead to it, as written in the rule's own words."""


def find_secrets(files: Iterable[tuple[str, bytes]], artifacts: Sequence[Artifact] = ()) -> tuple[Secret, ...]:
    """Every secret in the credential slots of the artifacts and, by provider shape, in every file's text."""
    found: list[Secret] = []
    for path, data in files:
        found.extend(shaped_secrets(path, data))
    for artifact in artifacts:
        found.extend(slot_secrets(artifact))
    unique: dict[tuple[str, int, str], Secret] = {}
    for secret in found:
        key = (secret.path, secret.line, secret.value)
        if key not in unique or (unique[key].slot is None and secret.slot is not None):
            unique[key] = secret
    return tuple(sorted(unique.values(), key=lambda item: (item.path, item.line, item.slot is None)))


def slot_secrets(artifact: Artifact) -> Iterator[Secret]:
    """Hard-coded values in the credential slots of an MCP server entry, or of a settings file's ``env``.

    The values are the entry as the parser read it (``declared``), in every client's shape; each is
    placed on its line inside the entry's declaration.
    """
    if artifact.kind is ComponentKind.MCP_SERVER and artifact.scope is not Scope.REMOTE:
        place = _Place(artifact)
        yield from _slots(place, artifact.declared)
        yield from _argument_secrets(place, artifact.declared)
    elif artifact.kind is ComponentKind.SETTINGS:
        block = artifact.declared.get("env")
        if isinstance(block, Mapping):
            yield from _mapping_secrets(_Place(artifact), block, ("env",), any_key=True)


class _Place:
    """Finds the line of a value inside an artifact's declaration."""

    def __init__(self, artifact: Artifact) -> None:
        self.path = artifact.source.path
        self.data = artifact.source.data
        span = artifact.span or artifact.source.whole()
        self.start, self.end, self.first = span.start_offset, span.end_offset, span.start_line

    def line(self, written: str) -> int:
        for needle in (written, json.dumps(written)[1:-1]):
            at = self.data.find(needle.encode("utf-8", "surrogateescape"), self.start, self.end)
            if at != -1:
                return self.data.count(b"\n", 0, at) + 1
        return self.first


def _slots(place: _Place, entry: Mapping[str, Any]) -> Iterator[Secret]:
    for slot in _SLOT_MAPS:
        block = entry.get(slot)
        if isinstance(block, Mapping):
            yield from _mapping_secrets(place, block, (slot,), any_key=slot in {"env", "environment", "headers"})
    for slot in _SLOT_SCALARS:
        value = entry.get(slot)
        if isinstance(value, str):
            secret = _secret_value(value, slot, any_key=True)
            if secret is not None:
                yield _placed(place, (slot,), value, secret)
    url = entry.get("url")
    if isinstance(url, str):
        credentials = _URL_CREDENTIALS.match(url.strip())
        if credentials is not None and _secret_value(credentials.group("password"), "password") is not None:
            yield _placed(place, ("url",), url, credentials.group("password"))


def _mapping_secrets(
    place: _Place, block: Mapping[str, Any], keys: tuple[str, ...], *, any_key: bool
) -> Iterator[Secret]:
    for name, value in block.items():
        if isinstance(value, Mapping):
            yield from _mapping_secrets(place, value, (*keys, str(name)), any_key=any_key)
        elif isinstance(value, str):
            secret = _secret_value(value, str(name), any_key=any_key)
            if secret is not None:
                yield _placed(place, (*keys, str(name)), value, secret)


def _argument_secrets(place: _Place, entry: Mapping[str, Any]) -> Iterator[Secret]:
    args = entry.get("args")
    if not isinstance(args, list):
        return
    words = [str(item) for item in args]
    for index, word in enumerate(words):
        flag, _, inline = word.partition("=")
        if not _ARG_FLAG.match(flag):
            continue
        value = inline if inline else (words[index + 1] if index + 1 < len(words) else "")
        secret = _secret_value(value, flag.lstrip("-"))
        if secret is not None:
            yield _placed(place, ("args",), value, secret)


def _placed(place: _Place, keys: tuple[str, ...], written: str, secret: str) -> Secret:
    return Secret(place.path, place.line(written), secret, _provider(secret), keys)


def _secret_value(value: str, key: str, *, any_key: bool = False) -> str | None:
    """The secret in a slot's value when the value is hard-coded and looks like one; otherwise ``None``."""
    text = value.strip()
    bare = _SCHEME.sub("", text)
    remainder = _SUBSTITUTION.sub("", bare).strip()
    if len(remainder) < MIN_SECRET_CHARS or remainder != bare.strip():
        return None  # a reference, perhaps with a prefix or suffix around it
    if _PLACEHOLDER.search(remainder) or len(set(remainder)) < 4 or " " in remainder:
        return None
    if _provider(remainder) is not None:
        return remainder
    if remainder.startswith(("http://", "https://", "/", "./", "~/")) or remainder.isdigit():
        return None
    named = _CREDENTIAL_KEY.search(key) is not None and _NOT_A_CREDENTIAL_KEY.search(key) is None
    if named and _classes(remainder) >= 2:
        return remainder
    if any_key and _random(remainder):
        return remainder
    return None


def _random(value: str) -> bool:
    """Long and random: high entropy, and either hexadecimal or upper case, lower case and digits mixed."""
    if len(value) < MIN_RANDOM_CHARS or entropy(value) < MIN_RANDOM_ENTROPY:
        return False
    if re.fullmatch(r"[0-9a-f]{32,}|[0-9A-F]{32,}", value):
        return True
    mixed = any(char.islower() for char in value) and any(char.isupper() for char in value)
    return mixed and any(char.isdigit() for char in value)


def shaped_secrets(path: str, data: bytes) -> Iterator[Secret]:
    """Provider-shaped tokens and private key blocks anywhere in a file's text."""
    text = data.decode("utf-8", "replace")
    if not any(marker in text for marker in _MARKERS):
        return
    for number, line in enumerate(text.split("\n"), start=1):
        for provider, pattern in PROVIDERS:
            for found in pattern.finditer(line):
                value = found.group()
                if "EXAMPLE" in value.upper() or _PLACEHOLDER.search(value) or len(set(value)) < 8:
                    continue
                yield Secret(path, number, value, provider)
    for found in _KEY_BEGIN.finditer(text):
        end = _KEY_END.search(text, found.end(), found.end() + MAX_KEY_CHARS)
        if end is None:
            continue
        body = text[found.end() : end.start()]
        if len(body.strip()) < 64 or _PLACEHOLDER.search(body):
            continue
        begins = text.count("\n", 0, found.start()) + 1
        for part in body.split("\n"):
            if len(part.strip()) >= MIN_SECRET_CHARS:
                yield Secret(path, begins, part.strip(), "private key")


_MARKERS = (
    "AKIA",
    "ASIA",
    "gh",
    "github_pat_",
    "glpat-",
    "xox",
    "hooks.slack.com",
    "sk-",
    "AIza",
    "_live_",
    "npm_",
    "hf_",
    "pypi-",
    "SG.",
    "PRIVATE KEY",
)


def _provider(value: str) -> str | None:
    for provider, pattern in PROVIDERS:
        if pattern.search(value) and "EXAMPLE" not in value.upper():
            return provider
    return None


def _classes(value: str) -> int:
    return sum(
        (
            any(char.islower() for char in value),
            any(char.isupper() for char in value),
            any(char.isdigit() for char in value),
            any(not char.isalnum() for char in value),
        )
    )


def entropy(value: str) -> float:
    """Shannon entropy of ``value`` in bits per character."""
    counts = Counter(value)
    total = len(value)
    return -sum(count / total * math.log2(count / total) for count in counts.values())


def redacted(value: str) -> str:
    return f"⟦redacted: {len(value)} characters⟧"


class Redactor:
    """Removes every secret value a scan found from text before it is kept or serialised."""

    def __init__(self, values: Iterable[str]) -> None:
        self.values = tuple(sorted({value for value in values if value}, key=len, reverse=True))

    def __bool__(self) -> bool:
        return bool(self.values)

    def text(self, text: str) -> str:
        for value in self.values:
            if value in text:
                text = text.replace(value, redacted(value))
        return text

    def optional(self, text: str | None) -> str | None:
        return None if text is None else self.text(text)

    def json(self, value: Any) -> Any:
        """A JSON-shaped value with every string redacted, keys included."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, Mapping):
            return {self.text(str(key)): self.json(item) for key, item in value.items()}
        if isinstance(value, list | tuple):
            return [self.json(item) for item in value]
        return value

    def dataclass[T](self, record: T, *names: str) -> T:
        """``record`` with the named text fields redacted."""
        changes = {name: self.optional(getattr(record, name)) for name in names}
        if all(changes[name] == getattr(record, name) for name in names):
            return record
        return replace(record, **changes)  # type: ignore[type-var]
