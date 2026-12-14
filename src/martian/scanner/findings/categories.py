"""Finding categories and their mapping to OWASP, MITRE ATLAS and CWE (MartianSecurity/martian-notes#401).

The categories and the mapping live in ``data/categories.json``. Each public list there records
its version, its status and where it was read, because the lists have different standing: the
OWASP Agentic Skills Top 10 is an incubator project, the OWASP MCP Top 10 is in beta, and the two
AI-specific CWE entries are incomplete. Ids and titles only; no list text is copied.

Each category also names the pipeline stages that must have run before the scan may show it as
clear (MartianSecurity/martian-notes#400).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

from martian.scanner.findings.levels import Stage, uses_reserved_word


class Category(StrEnum):
    DISTRIBUTION_CREDIBILITY = "distribution_credibility"
    SUPPLY_CHAIN = "supply_chain"
    EXTERNAL_INSTRUCTION_SOURCE = "external_instruction_source"
    PROMPT_INJECTION = "prompt_injection"
    DATA_EXFILTRATION = "data_exfiltration"
    EXCESSIVE_ACTIONS = "excessive_actions"
    SERVER_INTEGRITY = "server_integrity"
    HIDDEN_BEHAVIOUR = "hidden_behaviour"
    UNSAFE_CONFIGURATION = "unsafe_configuration"
    AGENT_CODE_WEAKNESS = "agent_code_weakness"


class ListStatus(StrEnum):
    """How settled a public list is. A mapping to an incubator or beta list may change with it."""

    INCUBATOR = "incubator"
    BETA = "beta"
    RELEASED = "released"


class TaxonomyError(ValueError):
    """The categories file breaks its own rules. The message names the place."""


@dataclass(frozen=True)
class StandardList:
    """One public list the categories map to, with its version and standing."""

    list_id: str
    title: str
    publisher: str
    version: str
    status: ListStatus
    status_note: str
    url: str
    retrieved: date
    licence: str
    entries: Mapping[str, str]
    """Entry id to title."""


@dataclass(frozen=True)
class MappingRef:
    list_id: str
    entry_id: str


@dataclass(frozen=True)
class CategoryInfo:
    category: Category
    title: str
    description: str
    requires_stages: frozenset[Stage]
    """The stages that must have run before this category may be shown as clear."""
    mappings: tuple[MappingRef, ...]


@dataclass(frozen=True)
class Taxonomy:
    lists: Mapping[str, StandardList]
    categories: Mapping[Category, CategoryInfo]

    def has(self, ref: MappingRef) -> bool:
        standard = self.lists.get(ref.list_id)
        return standard is not None and ref.entry_id in standard.entries

    def title_of(self, ref: MappingRef) -> str:
        return self.lists[ref.list_id].entries[ref.entry_id]


DATA_FILE = "categories.json"


def load_taxonomy(path: Path | None = None) -> Taxonomy:
    """Read and check the categories file; the packaged one unless ``path`` is given."""
    if path is None:
        text = resources.files("martian.scanner.findings").joinpath("data", DATA_FILE).read_text("utf-8")
    else:
        text = path.read_text("utf-8")
    return parse_taxonomy(json.loads(text))


@cache
def taxonomy() -> Taxonomy:
    """The packaged taxonomy, read once."""
    return load_taxonomy()


def parse_taxonomy(data: Mapping[str, Any]) -> Taxonomy:
    lists = {list_id: _parse_list(list_id, raw) for list_id, raw in _object(data, "lists", "file").items()}
    raw_categories = _object(data, "categories", "file")
    unknown = sorted(set(raw_categories) - {item.value for item in Category})
    if unknown:
        raise TaxonomyError(f"unknown categories: {', '.join(unknown)}")
    missing = sorted({item.value for item in Category} - set(raw_categories))
    if missing:
        raise TaxonomyError(f"categories without an entry: {', '.join(missing)}")
    categories = {Category(name): _parse_category(Category(name), raw, lists) for name, raw in raw_categories.items()}
    return Taxonomy(lists=lists, categories=categories)


_LIST_FIELDS = ("title", "publisher", "version", "status", "status_note", "url", "retrieved", "licence", "entries")


def _parse_list(list_id: str, raw: Any) -> StandardList:
    where = f"list {list_id}"
    if not isinstance(raw, Mapping):
        raise TaxonomyError(f"{where} must be an object")
    for name in _LIST_FIELDS:
        if name not in raw or raw[name] in (None, "", {}):
            raise TaxonomyError(f"{where} is missing {name}")
    try:
        status = ListStatus(raw["status"])
    except ValueError:
        raise TaxonomyError(f"{where} has status {raw['status']!r}; use incubator, beta or released") from None
    try:
        retrieved = date.fromisoformat(raw["retrieved"])
    except (TypeError, ValueError):
        raise TaxonomyError(f"{where} has a retrieved date that is not YYYY-MM-DD") from None
    entries = raw["entries"]
    if not isinstance(entries, Mapping) or not all(
        isinstance(key, str) and isinstance(value, str) and value for key, value in entries.items()
    ):
        raise TaxonomyError(f"{where} entries must map ids to titles")
    return StandardList(
        list_id=list_id,
        title=raw["title"],
        publisher=raw["publisher"],
        version=raw["version"],
        status=status,
        status_note=raw["status_note"],
        url=raw["url"],
        retrieved=retrieved,
        licence=raw["licence"],
        entries=dict(entries),
    )


def _parse_category(category: Category, raw: Any, lists: Mapping[str, StandardList]) -> CategoryInfo:
    where = f"category {category.value}"
    if not isinstance(raw, Mapping):
        raise TaxonomyError(f"{where} must be an object")
    for name in ("title", "description"):
        if not isinstance(raw.get(name), str) or not raw[name]:
            raise TaxonomyError(f"{where} is missing {name}")
        if uses_reserved_word(raw[name]):
            raise TaxonomyError(f'{where} {name} says "malicious"; a category is not a verdict')
    stages = raw.get("requires_stages")
    if not isinstance(stages, list) or not stages:
        raise TaxonomyError(f"{where} is missing requires_stages")
    try:
        required = frozenset(Stage(stage) for stage in stages)
    except ValueError as error:
        raise TaxonomyError(f"{where}: {error}") from None
    refs = parse_mappings(_object(raw, "mappings", where), lists, where)
    if not refs:
        raise TaxonomyError(f"{where} has no mapping")
    return CategoryInfo(
        category=category,
        title=raw["title"],
        description=raw["description"],
        requires_stages=required,
        mappings=refs,
    )


def parse_mappings(raw: Mapping[str, Any], lists: Mapping[str, StandardList], where: str) -> tuple[MappingRef, ...]:
    """``{list id: [entry id, ...]}`` to references, refusing a list or an id the file does not hold."""
    refs: list[MappingRef] = []
    for list_id, ids in raw.items():
        if list_id not in lists:
            raise TaxonomyError(f"{where} maps to unknown list {list_id}")
        if not isinstance(ids, list | tuple) or not ids:
            raise TaxonomyError(f"{where} lists no ids for {list_id}")
        for entry_id in ids:
            if entry_id not in lists[list_id].entries:
                raise TaxonomyError(f"{where} maps to {entry_id}, which {list_id} does not hold")
            refs.append(MappingRef(list_id, entry_id))
    return tuple(refs)


def _object(data: Mapping[str, Any], key: str, where: str) -> Mapping[str, Any]:
    value = data.get(key)
    if not isinstance(value, Mapping):
        raise TaxonomyError(f"{where} is missing {key}")
    return value
