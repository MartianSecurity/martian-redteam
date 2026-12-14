"""Content rules and the rule engine (MartianSecurity/martian-notes#420).

- ``model``: a loaded rule, what it reads (``RuleInput``) and what it reports (``Match``).
- ``format``: the pack file format and its loader (#421); ``docs/rules.md`` describes it.
- ``engine``: runs a rule set over a scan and returns findings with locations.
- ``checks``: the checks written in code that ``code`` rules name.
- ``register``: the licence register every pack file must be in (#422); ``register.json``.
- ``versions``: each pack's version, content hash and changelog (#516); ``versions.json``.
- ``packs/``: the shipped pack files; ``notices/``: the notices of imported packs.

``RULE_PACK`` is every rule's declaration: the skill parser's ``SKILL-MANIFEST-MALFORMED`` and
every rule in the shipped packs. ``tests/test_rule_pack.py`` runs
``martian.scanner.findings.check_rule_pack`` over it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

from martian.scanner.findings.rule_meta import RuleMeta
from martian.scanner.parsers.skill import SKILL_MANIFEST_MALFORMED
from martian.scanner.rules.checks import CHECKS
from martian.scanner.rules.format import Pack, RuleFormatError, load_pack
from martian.scanner.rules.model import Check, Maturity, Rule
from martian.scanner.rules.register import (
    NOTICES_DIR,
    REGISTER_PATH,
    PackEntry,
    Register,
    RegisterError,
    check_register,
    load_register,
)
from martian.scanner.rules.versions import VERSIONS_PATH, PackVersion, VersionError, load_versions, pack_versions

PACKS_DIR = Path(__file__).with_name("packs")


@dataclass(frozen=True)
class RuleSet:
    packs: tuple[Pack, ...]
    register: Register
    versions: tuple[PackVersion, ...] = ()
    """Each pack's released version and content hash; empty for a rule set loaded without the changelog."""

    def version_of(self, pack_id: str) -> PackVersion | None:
        return next((item for item in self.versions if item.pack == pack_id), None)

    @property
    def rules(self) -> tuple[Rule, ...]:
        return tuple(rule for pack in self.packs for rule in pack.rules)

    def entry(self, pack: Pack) -> PackEntry:
        found = self.register.entry_for(pack.path.name)
        if found is None:  # load_rule_set refuses an unregistered pack
            raise RegisterError(f"{pack.path.name} is not in the licence register")
        return found


def load_rule_set(
    packs_dir: Path = PACKS_DIR,
    checks: Mapping[str, Check] = CHECKS,
    *,
    register_path: Path = REGISTER_PATH,
    notices_dir: Path = NOTICES_DIR,
    versions_path: Path | None = VERSIONS_PATH,
) -> RuleSet:
    """Every pack file in ``packs_dir``, in name order, once the licence register accepts them all.

    Refuses an unregistered pack, a pack whose id is not the registered one, and a rule id used twice.
    With ``versions_path`` (the shipped changelog by default) each pack gets its released version, and
    a pack whose content changed without a new version is refused (``martian.scanner.rules.versions``);
    ``None`` loads a pack folder of a test or an experiment without versions.
    """
    if not packs_dir.is_dir():
        raise RuleFormatError(f"no rule pack folder at {packs_dir}")
    files = sorted(packs_dir.glob("*.yaml"))
    register = load_register(register_path)
    check_register(register, files, notices_dir)
    packs = tuple(load_pack(path, checks) for path in files)
    seen: dict[str, str] = {}
    for pack in packs:
        registered = register.entry_for(pack.path.name)
        if registered is None or registered.pack != pack.pack_id:
            raise RegisterError(f"{pack.path.name}: pack id {pack.pack_id!r} is not the one in the licence register")
        for rule in pack.rules:
            if rule.rule_id in seen:
                raise RuleFormatError(f"{pack.path.name}: rule id {rule.rule_id} is also in {seen[rule.rule_id]}")
            seen[rule.rule_id] = pack.path.name
    versions = () if versions_path is None else pack_versions(packs, checks, load_versions(versions_path))
    return RuleSet(packs, register, versions)


@cache
def _shipped_packs() -> RuleSet:
    """The shipped packs, loaded once, before their versions are checked."""
    return load_rule_set(versions_path=None)


@cache
def default_rule_set() -> RuleSet:
    """The shipped packs with their released versions. Refuses a pack changed without a new version."""
    shipped = _shipped_packs()
    return replace(shipped, versions=pack_versions(shipped.packs, CHECKS, load_versions(VERSIONS_PATH)))


# Every rule's declaration. Read from the packs alone, so that a pack changed without a new version can
# still be imported, measured and given its version (scripts/rule_versions.py); a scan refuses it.
RULE_PACK: tuple[RuleMeta, ...] = (SKILL_MANIFEST_MALFORMED, *(rule.meta for rule in _shipped_packs().rules))

__all__ = [
    "RULE_PACK",
    "Maturity",
    "RegisterError",
    "Rule",
    "RuleFormatError",
    "PackVersion",
    "RuleSet",
    "VersionError",
    "default_rule_set",
    "load_rule_set",
]
