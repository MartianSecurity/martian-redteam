"""Secrets in agent configuration (MartianSecurity/martian-notes#426).

The rules stage finds the secrets once per scan (``martian.scanner.secrets.find_secrets``) and
passes them in ``RuleInput.secrets``; these checks report them. The excerpt is the line with every
secret on it replaced by ``⟦redacted: N characters⟧``, and the message names the provider (from
this module's own table) and the slot, never the value.

- ``config_slot_secrets``: a hard-coded value in an environment block, a header, an auth or OAuth
  setting or a credential flag of an MCP server entry, or in a settings file's ``env``. A
  structural fact (level 2): the value sits where a client sends it as a credential.
- ``provider_tokens``: a provider-shaped token or a private key block anywhere else (level 1).
"""

from __future__ import annotations

from collections.abc import Iterator

from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.rules.model import Match, Rule, RuleContext
from martian.scanner.rules.text import bounded, printable
from martian.scanner.secrets import Redactor, Secret

_SLOT_NAMES = {
    "env": "an environment block",
    "environment": "an environment block",
    "headers": "a request header",
    "http_headers": "a request header",
    "oauth": "an OAuth setting",
    "auth": "an auth setting",
    "authentication": "an auth setting",
    "args": "a command-line argument",
    "url": "the server URL",
}


def config_slot_secrets(rule: Rule, context: RuleContext) -> Iterator[Match]:
    yield from _report(rule, context, slotted=True)


def provider_tokens(rule: Rule, context: RuleContext) -> Iterator[Match]:
    yield from _report(rule, context, slotted=False)


def _report(rule: Rule, context: RuleContext, *, slotted: bool) -> Iterator[Match]:
    applicable = {item.path for item in context.files()} | {artifact.source.path for artifact in context.artifacts()}
    files = {item.path: item for item in context.all_files}
    redactor = Redactor(secret.value for secret in context.scan.secrets)
    slotted_lines = {(secret.path, secret.line) for secret in context.scan.secrets if secret.slot is not None}
    by_line: dict[tuple[str, int], list[Secret]] = {}
    for secret in context.scan.secrets:
        if secret.path not in applicable or (secret.slot is not None) != slotted:
            continue
        if not slotted and (secret.path, secret.line) in slotted_lines:
            continue  # the slot rule reports this line
        by_line.setdefault((secret.path, secret.line), []).append(secret)
    for (path, line), found in sorted(by_line.items()):
        item = files.get(path)
        excerpt = None
        if item is not None:
            excerpt = bounded(printable(redactor.text(context.view(item).line(line))))
        level = EvidenceLevel(rule.meta.max_level)
        yield Match(path, level, line, line, excerpt, message=f"{rule.meta.message} {_detail(found)}")


def _detail(found: list[Secret]) -> str:
    parts = []
    for secret in found:
        where = ""
        if secret.slot is not None:
            slot = next((_SLOT_NAMES[key] for key in reversed(secret.slot) if key in _SLOT_NAMES), "a credential slot")
            where = f" in {slot}"
        article = "an" if secret.provider and secret.provider[0] in "AEIOU" else "a"
        kind = f"{article} {secret.provider}" if secret.provider else "a hard-coded value"
        parts.append(f"{kind}{where} ({len(secret.value)} characters)")
    return "Found: " + "; ".join(parts) + ". The value is redacted here and is not stored."
