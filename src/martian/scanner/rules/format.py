"""The rule pack format and its loader (MartianSecurity/martian-notes#421).

A pack is a YAML file: ``pack`` (its id in the licence register) and ``rules``, a list of rules.
Every rule declares its id, kind, category, default severity, highest evidence level, maturity,
the file and component kinds it applies to, title, message and fix, and the matcher of its kind.
The loader refuses a rule that lacks a required field, has a field it does not know, or declares
a value outside its vocabulary, and names the pack, the rule and the field. ``docs/rules.md``
describes the format.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from martian.scanner.artifacts import CapabilityKind, ComponentKind
from martian.scanner.findings.categories import Category
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Severity
from martian.scanner.findings.rule_meta import RuleMeta
from martian.scanner.model import FileKind
from martian.scanner.rules.model import (
    RULE_STAGE_MAX_LEVEL,
    AppliesTo,
    Check,
    Maturity,
    Rule,
    RuleKind,
    Selector,
    Unless,
)


class RuleFormatError(ValueError):
    """A pack file breaks the rule format. The message names the pack, the rule and the field."""


REQUIRED = (
    "id",
    "kind",
    "category",
    "severity",
    "max_level",
    "maturity",
    "applies_to",
    "title",
    "message",
    "fix",
)
OPTIONAL = ("mappings", "normalise", "unless", "exclude")
BY_KIND: dict[RuleKind, tuple[str, ...]] = {
    RuleKind.PATTERN: ("patterns",),
    RuleKind.STRUCTURAL: ("select",),
    RuleKind.CODE: ("check",),
}
LEVEL_BY_KIND: dict[RuleKind, frozenset[EvidenceLevel]] = {
    RuleKind.PATTERN: frozenset({EvidenceLevel.PATTERN}),
    RuleKind.STRUCTURAL: frozenset({EvidenceLevel.STRUCTURAL}),
    RuleKind.CODE: frozenset({EvidenceLevel.PATTERN, EvidenceLevel.STRUCTURAL}),
}
"""A pattern rule reports level 1 and a structural rule level 2; a check declares 1 or 2."""


@dataclass(frozen=True)
class Pack:
    pack_id: str
    path: Path
    rules: tuple[Rule, ...]


def load_pack(path: Path, checks: Mapping[str, Check]) -> Pack:
    """Read one pack file. ``checks`` names the code checks a ``code`` rule may refer to."""
    try:
        raw = yaml.safe_load(path.read_text("utf-8"))
    except yaml.YAMLError as error:
        raise RuleFormatError(f"{path.name}: not valid YAML: {error}") from None
    return parse_pack(raw, path, checks)


def parse_pack(raw: Any, path: Path, checks: Mapping[str, Check]) -> Pack:
    where = path.name
    if not isinstance(raw, Mapping):
        raise RuleFormatError(f"{where}: a pack is a mapping with pack and rules")
    unknown = sorted(set(raw) - {"pack", "rules"})
    if unknown:
        raise RuleFormatError(f"{where}: unknown field {unknown[0]!r}")
    pack_id = raw.get("pack")
    if not isinstance(pack_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", pack_id):
        raise RuleFormatError(f"{where}: missing required field 'pack' (lower-case words joined by hyphens)")
    rules = raw.get("rules")
    if not isinstance(rules, list) or not rules:
        raise RuleFormatError(f"{where}: missing required field 'rules' (a non-empty list)")
    parsed = tuple(parse_rule(item, f"{where}, rule {index + 1}", pack_id, checks) for index, item in enumerate(rules))
    return Pack(pack_id, path, parsed)


def parse_rule(raw: Any, where: str, pack_id: str, checks: Mapping[str, Check]) -> Rule:
    if not isinstance(raw, Mapping):
        raise RuleFormatError(f"{where}: a rule is a mapping")
    if isinstance(raw.get("id"), str):
        where = f"{where} ({raw['id']})"
    for name in REQUIRED:
        if name not in raw or raw[name] is None:
            raise RuleFormatError(f"{where}: missing required field {name!r}")
    kind = _enum(raw["kind"], RuleKind, where, "kind")
    for name in BY_KIND[kind]:
        if name not in raw or raw[name] is None:
            raise RuleFormatError(f"{where}: missing required field {name!r} for a {kind.value} rule")
    allowed = set(REQUIRED) | set(OPTIONAL) | set(BY_KIND[kind])
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise RuleFormatError(f"{where}: unknown field {unknown[0]!r} for a {kind.value} rule")

    level = raw["max_level"]
    if not isinstance(level, int) or isinstance(level, bool) or level not in {int(item) for item in EvidenceLevel}:
        raise RuleFormatError(f"{where}: field 'max_level' must be an evidence level from 0 to 6")
    max_level = EvidenceLevel(level)
    if max_level > RULE_STAGE_MAX_LEVEL or max_level not in LEVEL_BY_KIND[kind]:
        levels = " or ".join(str(int(item)) for item in sorted(LEVEL_BY_KIND[kind]))
        raise RuleFormatError(f"{where}: field 'max_level' must be {levels} for a {kind.value} rule")

    mappings = raw.get("mappings") or {}
    if not isinstance(mappings, Mapping) or not all(
        isinstance(ids, list) and all(isinstance(item, str) for item in ids) for ids in mappings.values()
    ):
        raise RuleFormatError(f"{where}: field 'mappings' must map a list id to a list of entry ids")

    for name in ("id", "title", "message", "fix"):
        if not isinstance(raw[name], str) or not raw[name].strip():
            raise RuleFormatError(f"{where}: field {name!r} must be text")
    meta = RuleMeta(
        rule_id=raw["id"],
        category=_enum(raw["category"], Category, where, "category"),
        severity=_enum(raw["severity"], Severity, where, "severity"),
        max_level=max_level,
        title=raw["title"].strip(),
        message=" ".join(raw["message"].split()),
        fix=" ".join(raw["fix"].split()),
        mappings={str(key): tuple(ids) for key, ids in mappings.items()},
    )
    applies_to = _applies_to(raw["applies_to"], where, kind)
    normalise = raw.get("normalise", False)
    if not isinstance(normalise, bool):
        raise RuleFormatError(f"{where}: field 'normalise' must be true or false")

    rule = Rule(
        meta=meta,
        kind=kind,
        maturity=_enum(raw["maturity"], Maturity, where, "maturity"),
        applies_to=applies_to,
        pack=pack_id,
        normalise=normalise,
        unless=_unless(raw["unless"], where) if raw.get("unless") is not None else None,
    )
    if kind is RuleKind.PATTERN:
        patterns = raw["patterns"]
        if not isinstance(patterns, list) or not patterns:
            raise RuleFormatError(f"{where}: field 'patterns' must be a non-empty list of regular expressions")
        compiled = tuple(_regex(item, where, "patterns") for item in patterns)
        exclude = raw.get("exclude") or []
        if not isinstance(exclude, list):
            raise RuleFormatError(f"{where}: field 'exclude' must be a list of regular expressions")
        return replace(rule, patterns=compiled, exclude=tuple(_regex(item, where, "exclude") for item in exclude))
    if raw.get("exclude") is not None:
        raise RuleFormatError(f"{where}: field 'exclude' is for pattern rules only")
    if kind is RuleKind.STRUCTURAL:
        if rule.unless is not None:
            raise RuleFormatError(f"{where}: field 'unless' is for pattern and code rules only")
        return replace(rule, select=_selector(raw["select"], where))
    name = raw["check"]
    if not isinstance(name, str) or name not in checks:
        raise RuleFormatError(f"{where}: field 'check' names no known check: {name!r}")
    return replace(rule, check=checks[name])


def _applies_to(raw: Any, where: str, kind: RuleKind) -> AppliesTo:
    if not isinstance(raw, Mapping) or set(raw) - {"files", "components"}:
        raise RuleFormatError(f"{where}: field 'applies_to' must be a mapping with files and components")
    files = frozenset(_enum(item, FileKind, where, "applies_to.files") for item in _list(raw, "files", where))
    components = frozenset(
        _enum(item, ComponentKind, where, "applies_to.components") for item in _list(raw, "components", where)
    )
    if not files and not components:
        raise RuleFormatError(f"{where}: field 'applies_to' names no file or component kind")
    if kind is RuleKind.PATTERN and not files:
        raise RuleFormatError(f"{where}: field 'applies_to.files' is required for a pattern rule")
    if kind is RuleKind.STRUCTURAL and not components:
        raise RuleFormatError(f"{where}: field 'applies_to.components' is required for a structural rule")
    return AppliesTo(files, components)


def _list(raw: Mapping[str, Any], key: str, where: str) -> list[Any]:
    value = raw.get(key, [])
    if not isinstance(value, list):
        raise RuleFormatError(f"{where}: field 'applies_to.{key}' must be a list")
    return value


def _unless(raw: Any, where: str) -> Unless:
    if not isinstance(raw, Mapping) or set(raw) != {"pattern", "files"}:
        raise RuleFormatError(f"{where}: field 'unless' must be a mapping with pattern and files")
    files = raw["files"]
    if not isinstance(files, list) or not files:
        raise RuleFormatError(f"{where}: field 'unless.files' must be a non-empty list")
    _regex(raw["pattern"], where, "unless.pattern")
    flags, body = re.fullmatch(r"(\(\?[aiLmsux]+\))?(.*)", raw["pattern"], re.DOTALL).groups()  # type: ignore[union-attr]
    return Unless(
        # Anchored where the match starts: the words must govern the command, not merely precede it.
        pattern=_regex(f"{flags or ''}(?:{body})\\Z", where, "unless.pattern"),
        files=frozenset(_enum(item, FileKind, where, "unless.files") for item in files),
    )


def _selector(raw: Any, where: str) -> Selector:
    if not isinstance(raw, Mapping):
        raise RuleFormatError(f"{where}: field 'select' must be a mapping")
    fact = raw.get("fact")
    if fact == "capability":
        if set(raw) != {"fact", "capability", "pattern"}:
            raise RuleFormatError(f"{where}: field 'select' for a capability needs capability and pattern")
        capability = _enum(raw["capability"], CapabilityKind, where, "select.capability")
        return Selector("capability", capability, _regex(raw["pattern"], where, "select.pattern"))
    if fact == "execution":
        if set(raw) != {"fact", "pattern"}:
            raise RuleFormatError(f"{where}: field 'select' for an execution needs pattern only")
        return Selector("execution", None, _regex(raw["pattern"], where, "select.pattern"))
    raise RuleFormatError(f"{where}: field 'select.fact' must be capability or execution")


def _regex(raw: Any, where: str, name: str) -> re.Pattern[str]:
    if not isinstance(raw, str) or not raw:
        raise RuleFormatError(f"{where}: field {name!r} must hold regular expressions as text")
    try:
        return re.compile(raw, re.MULTILINE)
    except re.error as error:
        raise RuleFormatError(f"{where}: field {name!r} has an invalid regular expression: {error}") from None


def _enum[E: StrEnum](raw: Any, enum: type[E], where: str, name: str) -> E:
    values = [item.value for item in enum]
    if not isinstance(raw, str) or raw not in values:
        raise RuleFormatError(f"{where}: field {name!r} must be one of {', '.join(values)}")
    return enum(raw)
