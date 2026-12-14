"""Language runtimes named in setup instructions and build files (MartianSecurity/martian-notes#441).

A runtime reference names a runtime and the version written, if any, and its target carries both
(``runtime:node@16.20.0``), so two versions named in one file are two references. It is read from:

- version managers in commands: ``nvm install 16.20.0``, ``fnm use 18``, ``volta install node@18.17.0``,
  ``pyenv install 3.8.10``, ``uv python install 3.12``, ``asdf install nodejs 18.0.0``,
  ``mise use python@3.11``, ``brew install python@3.11``, ``apt-get install python3.8``;
- official runtime base images: ``FROM node:16.20.0-alpine``, ``image: python:3.8``;
- prose: "Install Node.js 16.20.0", "requires Python 3.8.10", and "Install Python" with no version.

A version is pinned when it has three parts (``16.20.0``), a range when it names a release line
(``16``, ``3.8``), and unpinned when none is written. Only a pinned version is looked up; anything
else is reported as not determined, never as clean. Nothing is run.
"""

from __future__ import annotations

import re

from martian.scanner.artifacts import PinState, ReferenceKind, ReferenceRole
from martian.scanner.references.found import Found

ALIASES = {
    "node": "node",
    "nodejs": "node",
    "node.js": "node",
    "python": "python",
    "python3": "python",
    "cpython": "python",
    "go": "go",
    "golang": "go",
    "ruby": "ruby",
    "php": "php",
    "java": "java",
    "openjdk": "java",
    "jdk": "java",
    "deno": "deno",
    "bun": "bun",
}
"""Names a runtime is written as, to its canonical name."""

OFFICIAL_IMAGES = {
    "node": "node",
    "python": "python",
    "pypy": "python",
    "golang": "go",
    "ruby": "ruby",
    "php": "php",
    "openjdk": "java",
    "eclipse-temurin": "java",
    "amazoncorretto": "java",
    "denoland/deno": "deno",
    "oven/bun": "bun",
}
"""Docker Official Images (and the publishers' own images) whose tag starts with the runtime version."""

_EXACT = re.compile(r"^\d+\.\d+\.\d+$")
_PARTIAL = re.compile(r"^\d+(?:\.\d+)?$")
_VERSION_IN_TAG = re.compile(r"^v?(\d+(?:\.\d+){0,2})(?:[-_.][a-z].*)?$", re.IGNORECASE)
_VERBS = r"(?:install(?:ing|s)?|download|set\s+up|setup|requires?|required|needs?|use|upgrade\s+to|switch\s+to)"
_NAMES = r"(node(?:\.?js)?|python3?|golang|go|ruby|php|openjdk|java|jdk|deno|bun)"
_WITH_VERSION = re.compile(rf"\b{_NAMES}\s+(?:version\s+)?v?(\d+(?:\.\d+){{1,2}})\b", re.IGNORECASE)
_WITHOUT_VERSION = re.compile(
    r"\b(?:install|download|set\s+up)\s+(?:the\s+|a\s+)?(?:latest\s+)?(node(?:\.?js)?|python3?|ruby|php)\b"
    r"(?!\s*(?:\d|version|dependencies|deps|packages|modules|libraries|requirements|bindings|SDK|client|script))",
    re.IGNORECASE,
)
_VERB = re.compile(rf"\b{_VERBS}\b", re.IGNORECASE)


def pin_of(version: str | None) -> PinState:
    if version is None:
        return PinState.UNPINNED
    return PinState.PINNED if _EXACT.match(version) else PinState.RANGE


def runtime(name: str, version: str | None, role: ReferenceRole, value: str, via: str, start: int, end: int) -> Found:
    canonical = ALIASES.get(name.lower(), name.lower())
    cleaned = version.lstrip("vV") if version else None
    if cleaned is not None and not (_EXACT.match(cleaned) or _PARTIAL.match(cleaned)):
        cleaned = None
    return Found(
        ReferenceKind.RUNTIME,
        role,
        value,
        f"runtime:{canonical}@{cleaned}" if cleaned else f"runtime:{canonical}",
        via,
        start,
        end,
        ecosystem="runtime",
        name=canonical,
        version=cleaned,
        pin=pin_of(cleaned),
    )


def from_image(name: str, tag: str | None) -> tuple[str, str | None] | None:
    """The runtime and the version an official runtime image's tag names, or ``None`` for other images."""
    short = name.lower()
    for prefix in ("docker.io/library/", "docker.io/", "index.docker.io/library/", "library/"):
        short = short.removeprefix(prefix)
    canonical = OFFICIAL_IMAGES.get(short)
    if canonical is None:
        return None
    if tag is None or tag.startswith("sha256:"):
        return canonical, None
    match = _VERSION_IN_TAG.match(tag)
    return canonical, (match.group(1) if match else None)


def in_prose(text: str, *, skip: list[tuple[int, int]] | None = None) -> list[Found]:
    """Runtimes a line of prose tells the reader to install or requires, with the version when written."""
    if not _VERB.search(text):
        return []
    ranges = skip or []
    found: list[Found] = []
    taken: list[tuple[int, int]] = []
    for match in _WITH_VERSION.finditer(text):
        if any(begin <= match.start() < end for begin, end in ranges):
            continue
        found.append(
            runtime(
                match.group(1),
                match.group(2),
                ReferenceRole.DEPENDENCY,
                match.group(0),
                "text",
                match.start(),
                match.end(),
            )
        )
        taken.append((match.start(), match.end()))
    for match in _WITHOUT_VERSION.finditer(text):
        if any(begin <= match.start(1) < end for begin, end in [*ranges, *taken]):
            continue
        found.append(
            runtime(
                match.group(1), None, ReferenceRole.DEPENDENCY, match.group(1), "text", match.start(1), match.end(1)
            )
        )
    return found
