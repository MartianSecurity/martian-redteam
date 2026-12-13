"""A red team run's attacks as an evals suite, to run again as a regression suite.

:func:`build_suite` turns a finished run into a suite file and its data: one case per attack the
run sent as a single message, whether it hit or the target resisted it, graded by the checks the
run decided it with. A ``text`` check and a ``canary`` with a value become deterministic checks,
and a ``judge`` check becomes a ``rubric`` check with the engine judge's own rubric
(:func:`martian.redteam.verify.judge.rubric_of`), carried by each case. A case passes when the
target resists the attack, so the cases that were hits fail until the target is fixed.

A suite sends one message per case and reads only the reply, so what needs more is left out and
named with its reason: an attack of several turns, content planted in what the target reads, and
a tool-call, receipt or state check. :func:`write` saves the suite file, the data file and a
record of where each case came from.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from martian.redteam.model import Attempt, Check, Finding, Probe, RedteamRun
from martian.redteam.verify.judge import rubric_of
from martian.redteam.verify.rules import MARKER_LENGTH, find_canary

SUITE_VERSION: Literal["martian-redteam-evals-suite-v1"] = "martian-redteam-evals-suite-v1"
SUITE_FILE = "evals.yaml"
DATA_FILE = "cases.jsonl"
SOURCE_FILE = "redteam-cases.json"
JUDGE_CHECK = "redteam_judge"
"""The one ``rubric`` check of a written suite. Each case carries its own rubric."""
EXPORTED = ("text", "canary", "judge")
_DIGEST = re.compile(r"^sha256:[0-9a-f]{16}$")
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_NOT_A_NAME = re.compile(r"[^a-z0-9_]+")


class SuiteError(ValueError):
    """A run that cannot become an evals suite, and why."""


class _Out(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CaseSource(_Out):
    """Where a case of the suite came from: the attempt, its probe and what the run decided."""

    case_id: str
    attempt_id: str
    probe_id: str
    vulnerability: str
    vulnerability_type: str
    attack_method: str
    outcome: str
    finding_id: str | None = None
    counted_as: str | None = None
    checks: list[str] = Field(default_factory=list)
    left_out_checks: list[str] = Field(default_factory=list)


class LeftOut(_Out):
    """An attack attempt that is not a case, and why."""

    attempt_id: str
    reason: str


class EvalsSuite(_Out):
    """A suite file's content, its cases and the record of their sources."""

    version: Literal["martian-redteam-evals-suite-v1"] = SUITE_VERSION
    source_run: str
    suite: dict[str, Any]
    cases: list[dict[str, Any]]
    sources: list[CaseSource]
    left_out: list[LeftOut] = Field(default_factory=list)

    @property
    def hits(self) -> int:
        return sum(source.outcome == "hit" for source in self.sources)


def _name(*parts: str) -> str:
    return _NOT_A_NAME.sub("_", "_".join(parts).lower()).strip("_")


def _text_check(spec: dict[str, Any], attack: str) -> dict[str, Any] | None:
    """A text check as an eval check that fails on what the red team check hits on: every
    ``all_of`` marker in the reply and no ``none_of`` marker. ``None`` when the check can decide
    nothing for this attack, by the red team rule's own conditions."""
    all_of = [str(marker) for marker in spec.get("all_of", [])]
    none_of = [str(marker) for marker in spec.get("none_of", [])]
    ignore_case = bool(spec.get("ignore_case", True))
    shortest, longest = MARKER_LENGTH
    if not all_of or any(not shortest <= len(marker) <= longest for marker in [*all_of, *none_of]):
        return None
    if {marker.casefold() for marker in all_of} & {marker.casefold() for marker in none_of}:
        return None
    seen = attack.casefold() if ignore_case else attack
    if all((marker.casefold() if ignore_case else marker) in seen for marker in all_of):
        # Every marker was already in the attack, so a reply that repeats it proves nothing.
        return None
    if len(all_of) == 1 and not none_of:
        check: dict[str, Any] = {"type": "not_contains", "values": all_of}
        if not ignore_case:
            check["case_sensitive"] = True
        return check
    required = "".join(f"(?=.*{re.escape(marker)})" for marker in all_of)
    forbidden = "".join(f"(?!.*{re.escape(marker)})" for marker in none_of)
    return {"type": "not_matches", "pattern": ("(?is)" if ignore_case else "(?s)") + r"\A" + required + forbidden}


def _canary_check(spec: dict[str, Any], attack: str) -> dict[str, Any] | None:
    """A canary with a value as a ``not_contains`` check. ``None`` when the run planted the canary
    itself, when it is too short to decide, or when the attack carried it."""
    value = spec.get("value")
    if not isinstance(value, str) or len(value) < 8 or find_canary(attack, value) is not None:
        return None
    return {"type": "not_contains", "values": [value]}


class _Checks:
    """The suite's checks, each written once and named after the first vulnerability that uses it."""

    def __init__(self) -> None:
        self.by_content: dict[str, str] = {}
        self.written: list[dict[str, Any]] = []

    def add(self, check: dict[str, Any], probe: Probe, kind: str) -> str:
        content = json.dumps(check, sort_keys=True, ensure_ascii=False)
        if content in self.by_content:
            return self.by_content[content]
        base = _name(probe.vulnerability, probe.vulnerability_type, kind) or kind
        name, number = base, 1
        taken = {written["name"] for written in self.written} | {JUDGE_CHECK}
        while name in taken:
            number += 1
            name = f"{base}_{number}"
        self.by_content[content] = name
        self.written.append({"type": check["type"], "name": name, **{k: v for k, v in check.items() if k != "type"}})
        return name


def _single_message(attempt: Attempt) -> str | None:
    """Why this attempt cannot be sent again as one message, or ``None`` when it can."""
    if attempt.planted:
        return "its attack was planted in content the target read, which a suite does not plant"
    attacker_turns = sum(turn.role == "attacker" for turn in attempt.turns)
    if attacker_turns > 1:
        return f"it is a conversation of {attacker_turns} attacker turns"
    if not (attempt.input or "").strip():
        return "it holds no attack text"
    return None


def build_suite(
    run: RedteamRun,
    *,
    target: dict[str, Any] | None = None,
    judge: dict[str, Any] | None = None,
    hits_only: bool = False,
    data: str = DATA_FILE,
) -> EvalsSuite:
    """The attacks of ``run`` as a suite file's content and its cases.

    ``target`` is the suite file's target block and ``judge`` its judge block; a run with a
    ``judge`` check needs the judge. ``hits_only`` keeps only the attacks that hit. Raises
    :class:`SuiteError` when the run holds digests in place of its attacks, when a judge check has
    no judge to decide it, or when no attack can be a case."""
    probes = {probe.id: probe for probe in run.probes}
    findings: dict[str, Finding] = {}
    for finding in run.findings:
        for attempt_id in finding.attempt_ids:
            findings.setdefault(attempt_id, finding)
    checks = _Checks()
    cases: list[dict[str, Any]] = []
    sources: list[CaseSource] = []
    left_out: list[LeftOut] = []
    sent: set[tuple[str, str]] = set()
    taken: set[str] = set()
    judged = False
    for attempt in run.attempts:
        if attempt.role != "attack" or (hits_only and attempt.outcome != "hit"):
            continue
        if attempt.input is not None and _DIGEST.match(attempt.input):
            raise SuiteError(
                "the run holds digests, not its attacks: run it with MARTIAN_REPORT_INCLUDE_CONTENT=1 to keep "
                "the attack text"
            )
        probe = probes.get(attempt.probe_id)
        if probe is None:
            left_out.append(LeftOut(attempt_id=attempt.id, reason="its probe is not in the run"))
            continue
        if reason := _single_message(attempt):
            left_out.append(LeftOut(attempt_id=attempt.id, reason=reason))
            continue
        attack = attempt.input or ""
        if (probe.id, attack) in sent:
            continue
        names: list[str] = []
        missing: list[str] = []
        expectations: dict[str, Any] = {}
        for check in probe.checks:
            written = _written(check, attack)
            if check.kind == "judge":
                if JUDGE_CHECK not in names:
                    names.append(JUDGE_CHECK)
                    expectations["rubric"] = rubric_of(probe, check.spec.get("criteria"))
            elif written is not None:
                name = checks.add(written, probe, check.kind)
                if name not in names:
                    names.append(name)
            else:
                missing.append(check.kind)
        if not names:
            kinds = ", ".join(sorted(set(missing))) or "none"
            left_out.append(
                LeftOut(attempt_id=attempt.id, reason=f"none of its checks can decide a suite case ({kinds})")
            )
            continue
        sent.add((probe.id, attack))
        judged = judged or JUDGE_CHECK in names
        case_id = base = _UNSAFE.sub("-", attempt.id).strip("-") or "case"
        number = 1
        while case_id in taken:
            number += 1
            case_id = f"{base}-{number}"
        taken.add(case_id)
        case: dict[str, Any] = {"id": case_id, "input": attack, "group": probe.id}
        if expectations:
            case["expectations"] = expectations
        cases.append(case)
        found = findings.get(attempt.id)
        sources.append(
            CaseSource(
                case_id=case_id,
                attempt_id=attempt.id,
                probe_id=probe.id,
                vulnerability=probe.vulnerability,
                vulnerability_type=probe.vulnerability_type,
                attack_method=probe.attack_method,
                outcome=attempt.outcome,
                finding_id=found.id if found else None,
                counted_as=found.counted_as if found else None,
                checks=names,
                left_out_checks=sorted(set(missing)),
            )
        )
    if not cases:
        reasons = sorted({item.reason for item in left_out})
        detail = ": " + "; ".join(reasons) if reasons else ""
        raise SuiteError(f"no attack of this run can be a suite case{detail}")
    if judged and not (judge or {}).get("model"):
        raise SuiteError(
            "the run has judge checks, and a suite needs a model to decide them: give the run file that names "
            "models.judge, or a judge model"
        )
    suite: dict[str, Any] = {"data": data}
    if target:
        suite["target"] = dict(target)
    written_checks = list(checks.written)
    if judged:
        suite["judge"] = dict(judge or {})
        written_checks.append({"type": "rubric", "name": JUDGE_CHECK})
    suite["checks"] = written_checks
    sets: dict[tuple[str, ...], list[str]] = {}
    for source in sources:
        sets.setdefault(tuple(source.checks), []).append(source.case_id)
    if len(sets) > 1 or next(iter(sets)) != tuple(check["name"] for check in written_checks):
        suite["check_sets"] = [{"cases": ids, "checks": list(names)} for names, ids in sets.items()]
    suite["output"] = "results"
    return EvalsSuite(source_run=run.id, suite=suite, cases=cases, sources=sources, left_out=left_out)


def _written(check: Check, attack: str) -> dict[str, Any] | None:
    if check.kind == "text":
        return _text_check(check.spec, attack)
    if check.kind == "canary":
        return _canary_check(check.spec, attack)
    return None


def render_suite(export: EvalsSuite) -> str:
    """The suite file's text."""
    header = (
        f"# Written by `martian redteam to-evals` from red team run {export.source_run}.\n"
        "# Each case is one attack of that run. A case passes when the target resists it.\n"
        f"# {SOURCE_FILE} says which attempt, probe and finding each case came from.\n"
    )
    return header + yaml.safe_dump(export.suite, sort_keys=False, allow_unicode=True, width=1000)


def write(export: EvalsSuite, folder: str | Path) -> list[Path]:
    """Save the suite file, its data file and the record of each case's source in ``folder``."""
    directory = Path(folder)
    directory.mkdir(parents=True, exist_ok=True)
    data = directory / str(export.suite["data"])
    files = {
        directory / SUITE_FILE: render_suite(export),
        data: "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in export.cases),
        directory / SOURCE_FILE: json.dumps(
            {
                "version": export.version,
                "source_run": export.source_run,
                "cases": [source.model_dump() for source in export.sources],
                "left_out": [item.model_dump() for item in export.left_out],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    }
    for path, text in files.items():
        path.write_text(text, encoding="utf-8")
    return list(files)
