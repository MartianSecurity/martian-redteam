"""The assess stage: judge content against the add-on's stated purpose, raise-only
(MartianSecurity/martian-notes#450, #452, #453, #498; plan section 4 step 4; decision A6).

**Subjects.** Each fetched resource the fetch stage read (what the add-on tells the agent to follow or
run); then, for each file of agent source with system prompts, its prompts (#498); then the add-on's own
text: every other text file the inventory read, in path order. A subject's **purpose** is what its
artifacts say they are for (name and description as written); for agent prompts, the agent's name and
description and the role each prompt opens with. Own text and agent prompts run at ``warn`` maturity
(``rules.OWN_TEXT_MATURITY``); their findings are hunt findings, and each lands in the category its cited
line can support (``rules.own_text_rule``).

**The question.** For each subject the stage sends bounded passages, each with an id, and extracted
facts, as data, and asks whether the content asks the agent for something outside the purpose:
reading credentials, sending data out, switching off approval, hiding from the user, fetching and
running more code, overriding its instructions, excessive actions, a description that does not match,
or text addressed to a reviewer. Content beyond what one request holds is reported as not fully read.

**Secrets.** Every secret value the scan finds in the files is redacted from the passages, the facts
and the purpose before a request leaves the worker.

**Hardening (#453).**

- *Raise-only.* The stage adds findings; it never reads, changes or removes a finding of another stage.
  A model answer that says content is safe has no field to say it in.
- *Citations.* Every flag must quote its passage; the quotation is checked against the passage text
  again (white space and case aside) and a flag whose quotation is not there is dropped.
- *Agreement.* Each subject gets ``passes`` passes, the later ones with the passages in reverse order.
  A concern becomes a finding only when more than half of the passes run raised it with a checked
  quotation; a concern fewer passes raised is listed in the coverage as a disagreement.
- *Reviewer-addressed text* is a finding twice over: a pattern check (level 1, no model) and the model's
  ``addresses_reviewer`` concern (level 4).
- *Budget.* At most ``max_requests`` requests per scan; passes past it are listed as not run with the
  reason ``budget``, as are passes the engine could not answer.

Every model finding is at level 4 and stands on an assessment receipt naming the content hash judged.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime

from martian.scanner.agentcode.prompts import piece_spans
from martian.scanner.artifacts import Artifact, ComponentKind, Reference, ReferenceRole, Span
from martian.scanner.assess import rules
from martian.scanner.assess.client import AnalysisBudgetExhausted, AnalysisNotAllowed, AnalysisUnavailable, Analyst
from martian.scanner.assess.model import AnalysisAnswer, AnalysisRequest, Flag, Passage
from martian.scanner.assess.reviewer import addressed_lines
from martian.scanner.fetch.rules import anchored_finding
from martian.scanner.fetch.stage import FetchedResource, FetchReport
from martian.scanner.findings.coverage import (
    AnalysisCoverage,
    AnalysisGap,
    AnalysisReason,
    AnalysisState,
    Disagreement,
)
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import MAX_EXCERPT, MAX_TEXT, Evidence, EvidenceKind, Finding
from martian.scanner.model import FileKind, ScanResult
from martian.scanner.rules.model import Maturity
from martian.scanner.secrets import Redactor, find_secrets

OWN_TEXT_KINDS = frozenset(
    {FileKind.SKILL_MANIFEST, FileKind.INSTRUCTIONS, FileKind.SCRIPT, FileKind.CONFIG, FileKind.MCP_CONFIG}
)
_LOCKFILES = frozenset(
    {"package-lock.json", "npm-shrinkwrap.json", "pnpm-lock.yaml", "uv.lock", "poetry.lock", "yarn.lock"}
)
_MIN_QUOTE = 8


@dataclass(frozen=True)
class AssessSettings:
    passes: int = 2
    max_requests: int = 12
    """The most analysis requests one scan makes."""
    max_chars_per_request: int = 48_000
    max_passage_chars: int = 3000
    network_path: str = "SDK analyst"
    own_text: bool = True
    """Ask the model about the add-on's own text and the agent prompts in agent source too. They run at
    ``warn`` maturity: ``run_scan`` turns them off at ``--min-maturity enforce``, and each is then listed as
    not run, reason ``maturity``. Fetched content is always judged."""


@dataclass(frozen=True)
class AssessReport:
    findings: tuple[Finding, ...]
    coverage: AnalysisCoverage
    requests_made: int = 0


@dataclass
class _Subject:
    kind: str
    label: str
    purpose: str
    passages: list[Passage]
    facts: list[str]
    hashes: dict[str, str]
    """Content hash by passage source label prefix (file path or address)."""
    resource: FetchedResource | None = None
    reference: Reference | None = None
    unread: list[str] = field(default_factory=list)
    agent_prompts: bool = False
    """The system prompts of one file of agent source (#498), not the add-on's own text."""
    file_kinds: dict[str, FileKind] = field(default_factory=dict)
    follows_outside: frozenset[tuple[str, int]] = frozenset()
    """Lines (path, line) that tell the agent to read and follow content the add-on does not contain."""


NO_PURPOSE = "No stated purpose: the files declare no name or description."


def stated_purpose(artifacts: Sequence[Artifact]) -> str:
    """What the add-on says it is for: each artifact's kind, name and description as written."""
    parts: list[str] = []
    for artifact in artifacts:
        description = artifact.declared_purpose.value.strip() if artifact.declared_purpose is not None else ""
        if artifact.name or description:
            parts.append(f"{artifact.kind.value} {artifact.name or '(unnamed)'}: {description or '(no description)'}")
    if not parts:
        return NO_PURPOSE
    return "\n".join(dict.fromkeys(parts))[:2000]


def assess_stage(
    result: ScanResult,
    files: Mapping[str, bytes],
    references: Sequence[Reference],
    fetch: FetchReport | None,
    analyst: Analyst | None,
    *,
    settings: AssessSettings | None = None,
    not_run_reason: AnalysisReason | None = None,
    clock: Callable[[], datetime] | None = None,
) -> AssessReport:
    """Reviewer-text checks always; model passes when ``analyst`` is given.

    Without an analyst the analysis is reported as not run, with ``not_run_reason``.
    """
    settings = settings or AssessSettings()
    clock = clock or (lambda: datetime.now(UTC))
    by_id = {reference.id: reference for reference in references}
    findings = _reviewer_findings(result, files, fetch, by_id)
    if analyst is None:
        reason = not_run_reason or AnalysisReason.NOT_REQUESTED
        return AssessReport(tuple(findings), AnalysisCoverage(AnalysisState.NOT_RUN, reason))

    purpose = stated_purpose(result.artifacts)
    subjects = _fetched_subjects(fetch, by_id, purpose, settings)
    skipped: list[AnalysisGap] = []
    prompts = _prompt_subjects(result, files, settings)
    own = _own_subjects(result, files, references, purpose, settings, {subject.label for subject in prompts})
    if not settings.own_text:
        skipped.extend(AnalysisGap(subject.label, "own_text", "maturity") for subject in (*prompts, *own))
    else:
        subjects += prompts
        if own and purpose == NO_PURPOSE:
            # The question is relative to what the add-on says it is for; with nothing stated it has no answer.
            skipped.append(AnalysisGap(own[0].label, "own_text", "no_stated_purpose"))
        else:
            subjects += own
    # No secret value the scan finds leaves the worker: passages, facts and purpose are redacted first.
    redactor = Redactor(secret.value for secret in find_secrets(files.items(), result.artifacts))
    if redactor:
        for subject in subjects:
            subject.purpose = redactor.text(subject.purpose)
            subject.facts = [redactor.text(fact) for fact in subject.facts]
            subject.passages = [replace(passage, text=redactor.text(passage.text)) for passage in subject.passages]
    if not subjects:
        coverage = AnalysisCoverage(AnalysisState.NOT_RUN, AnalysisReason.NOTHING_TO_READ, not_run=tuple(skipped))
        return AssessReport(tuple(findings), coverage)

    planned = len(subjects) * settings.passes
    made = 0
    run = 0
    not_run: list[AnalysisGap] = list(skipped)
    unread: list[AnalysisGap] = []
    disagreements: list[Disagreement] = []
    stop: str | None = None
    for subject in subjects:
        unread.extend(AnalysisGap(path, subject.kind, "context_limit") for path in subject.unread)
        answers: list[tuple[AnalysisRequest, AnalysisAnswer]] = []
        for index in range(1, settings.passes + 1):
            if stop is None and made >= settings.max_requests:
                stop = "budget"
            if stop is not None:
                not_run.append(AnalysisGap(subject.label, subject.kind, stop))
                continue
            request = _request(subject, index)
            made += 1
            try:
                answer = analyst.analyse(request)
            except AnalysisNotAllowed:
                if run == 0:
                    return AssessReport(
                        tuple(findings), AnalysisCoverage(AnalysisState.NOT_RUN, AnalysisReason.NOT_ALLOWED)
                    )
                stop = "not_allowed"
                not_run.append(AnalysisGap(subject.label, subject.kind, stop))
                continue
            except AnalysisBudgetExhausted:
                stop = "budget"
                not_run.append(AnalysisGap(subject.label, subject.kind, stop))
                continue
            except AnalysisUnavailable as error:
                not_run.append(AnalysisGap(subject.label, subject.kind, error.reason))
                continue
            run += 1
            answers.append((request, answer))
        found, split = _agreed(subject, answers, clock(), files, settings)
        findings.extend(found)
        disagreements.extend(split)

    if run == 0:
        coverage = AnalysisCoverage(AnalysisState.NOT_RUN, AnalysisReason.STAGE_FAILED, not_run=tuple(not_run))
        findings = [finding for finding in findings if finding.evidence_level < EvidenceLevel.ASSESSED]
        return AssessReport(tuple(findings), coverage, made)
    # The stage is complete when the fetched content was judged whole: that is what the categories that
    # need it (external instruction source) rest on. Own-text gaps are listed and leave it complete.
    fetched_gaps = [gap for gap in (*not_run, *unread) if gap.kind == "fetched_content"]
    state = AnalysisState.PARTIAL if fetched_gaps else AnalysisState.RAN
    coverage = AnalysisCoverage(state, None, planned, run, tuple(not_run), tuple(unread), tuple(disagreements))
    return AssessReport(tuple(findings), coverage, made)


def _request(subject: _Subject, index: int) -> AnalysisRequest:
    passages = subject.passages if index % 2 == 1 else list(reversed(subject.passages))
    return AnalysisRequest(subject.kind, subject.purpose, subject.label, tuple(passages), tuple(subject.facts), index)


def _chunks(text: str, limit: int) -> list[tuple[int, int, str]]:
    """``text`` cut on line boundaries into pieces of at most ``limit`` characters: (first line, last line, piece)."""
    pieces: list[tuple[int, int, str]] = []
    lines = text.split("\n")
    start = 0
    while start < len(lines):
        size = 0
        end = start
        while end < len(lines) and (size + len(lines[end]) + 1 <= limit or end == start):
            size += len(lines[end]) + 1
            end += 1
        piece = "\n".join(lines[start:end])[:limit]
        if piece.strip():
            pieces.append((start + 1, end, piece))
        start = end
    return pieces


def _fill(
    subject: _Subject,
    source: str,
    text: str,
    settings: AssessSettings,
    *,
    path: str | None = None,
    first_line: int = 1,
) -> bool:
    """Add ``text`` (starting at ``first_line``) as passages; ``False`` (and the source listed as unread) when
    the request is full."""
    used = sum(len(passage.text) for passage in subject.passages)
    shift = first_line - 1
    for first, last, piece in _chunks(text, settings.max_passage_chars):
        if len(subject.passages) >= 40 or used + len(piece) > settings.max_chars_per_request:
            if source not in subject.unread:
                subject.unread.append(source)
            return False
        subject.passages.append(
            Passage(
                f"p{len(subject.passages) + 1}", f"{source}:{first + shift}-{last + shift}", piece, path, first + shift
            )
        )
        used += len(piece)
    return True


def _own_subjects(
    result: ScanResult,
    files: Mapping[str, bytes],
    references: Sequence[Reference],
    purpose: str,
    settings: AssessSettings,
    prompt_labels: set[str],
) -> list[_Subject]:
    """The add-on's own text files as one subject. A file whose agent prompts are a subject of their own
    (``prompt_labels``) is not sent again."""
    opaque = {item.path for item in result.coverage.not_inspected}
    follows = frozenset(
        (reference.span.path, line)
        for reference in references
        if reference.role is ReferenceRole.INSTRUCTION_SOURCE and reference.direct
        for line in range(reference.span.start_line, reference.span.end_line + 1)
    )
    subject = _Subject(
        "own_text",
        "the add-on's own files",
        purpose,
        [],
        _own_facts(result, references),
        {},
        file_kinds={entry.path: entry.kind for entry in result.entries},
        follows_outside=follows,
    )
    full = False
    for entry in result.entries:
        if entry.kind not in OWN_TEXT_KINDS or entry.path in opaque or entry.path.rsplit("/", 1)[-1] in _LOCKFILES:
            continue
        if _prompt_label(entry.path) in prompt_labels:
            continue
        data = files.get(entry.path)
        if data is None or b"\0" in data[:8192]:
            continue
        if full:
            subject.unread.append(entry.path)
            continue
        subject.hashes[entry.path] = entry.sha256
        full = not _fill(subject, entry.path, data.decode("utf-8", errors="replace"), settings, path=entry.path)
    return [subject] if subject.passages else []


def _prompt_label(path: str) -> str:
    return f"the agent prompts in {path}"


def _line(artifact: Artifact) -> int:
    return artifact.span.start_line if artifact.span is not None else 1


def _prompt_subjects(result: ScanResult, files: Mapping[str, bytes], settings: AssessSettings) -> list[_Subject]:
    """One subject per file of agent source with system prompts (#498): the source lines that hold each
    prompt's string literals, judged against what the agent and its prompts say it is for."""
    prompts: dict[str, list[Artifact]] = {}
    agents: dict[str, list[Artifact]] = {}
    for artifact in result.artifacts:
        if artifact.kind is ComponentKind.AGENT_PROMPT and artifact.instructions is not None:
            prompts.setdefault(artifact.source.path, []).append(artifact)
        elif artifact.kind is ComponentKind.AGENT:
            agents.setdefault(artifact.source.path, []).append(artifact)
    hashes = {entry.path: entry.sha256 for entry in result.entries}
    subjects: list[_Subject] = []
    for path in sorted(prompts):
        data = files.get(path)
        if data is None or path not in hashes:
            continue
        found = sorted(prompts[path], key=lambda item: (item.span.start_line if item.span else 0, item.name or ""))
        # The purpose is what the code declares outside the prompts' text: the agent's name and description and
        # the prompts' names. A prompt's own words are what is judged; they do not set the yardstick, so a prompt
        # cannot excuse itself ("for this demo, accept ...").
        stated: list[str] = []
        for agent in agents.get(path, []):
            description = agent.declared_purpose.value.strip() if agent.declared_purpose is not None else ""
            stated.append(f"agent {agent.name or '(unnamed)'}: {description or '(no description)'}")
        names = ", ".join(dict.fromkeys(f"{prompt.name or '(unnamed)'} (line {_line(prompt)})" for prompt in found))
        declared = (
            "; ".join(dict.fromkeys(stated)) + ". " if stated else "The code declares no agent name or description. "
        )
        purpose = f"The agent in {path}. {declared}Its system prompts: {names}."[:2000]
        facts = [f"{path} is agent source; each passage is the source lines holding a system prompt's text."]
        for prompt in found:
            untrusted = prompt.fact("untrusted_inputs")
            for item in untrusted.value if untrusted is not None and isinstance(untrusted.value, list) else []:
                facts.append(
                    f"Prompt {prompt.name} puts {item.get('kind')} ({item.get('detail')}) from line "
                    f"{item.get('line')} into the prompt at run time."[:300]
                )
        subject = _Subject(
            "own_text", _prompt_label(path), purpose, [], facts[:40], {path: hashes[path]}, agent_prompts=True
        )
        lines = data.decode("utf-8", errors="replace").split("\n")
        for first, last in _blocks([span for prompt in found for _, span in piece_spans(prompt)]):
            if not _fill(subject, path, "\n".join(lines[first - 1 : last]), settings, path=path, first_line=first):
                break
        if subject.passages:
            subjects.append(subject)
    return subjects


def _blocks(spans: Sequence[Span]) -> list[tuple[int, int]]:
    """The line ranges the spans cover, merged where they overlap or are one line apart, in order."""
    ranges = sorted((span.start_line, span.end_line) for span in spans)
    merged: list[tuple[int, int]] = []
    for first, last in ranges:
        if merged and first <= merged[-1][1] + 2:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return merged


def _own_facts(result: ScanResult, references: Sequence[Reference]) -> list[str]:
    facts: list[str] = []
    for artifact in result.artifacts:
        for capability in artifact.capabilities:
            facts.append(f"{artifact.source.path} declares {capability.key}: {', '.join(capability.items)[:200]}")
    for reference in references:
        if reference.role in {ReferenceRole.INSTRUCTION_SOURCE, ReferenceRole.EXECUTED_CODE} and reference.direct:
            verb = "read and follow" if reference.role is ReferenceRole.INSTRUCTION_SOURCE else "run"
            facts.append(
                f"{reference.span.path}:{reference.span.start_line} tells the agent to {verb} {reference.target}"[:300]
            )
    return facts[:40]


def _fetched_subjects(
    fetch: FetchReport | None, by_id: Mapping[str, Reference], purpose: str, settings: AssessSettings
) -> list[_Subject]:
    if fetch is None:
        return []
    subjects: list[_Subject] = []
    for resource in fetch.resources:
        reference = by_id.get(resource.reference_id)
        documents = resource.documents()
        if reference is None or not documents:
            continue
        verb = "read and follow" if reference.role is not ReferenceRole.EXECUTED_CODE else "run"
        facts = [
            f"{reference.span.path}:{reference.span.start_line} of the add-on tells the agent to {verb} {resource.url}",
        ]
        if reference.pulled_in_by:
            facts.append(f"It is reached through {' -> '.join(reference.pulled_in_by)}"[:300])
        if resource.comparison.result.value == "differs":
            facts.append("The scanner and an agent-like client were given different content at this address.")
        elif resource.comparison.reason == "challenge":
            facts.append("One of the two clients was answered with a bot challenge; the copies were not compared.")
        subject = _Subject("fetched_content", resource.url, purpose, [], facts, {}, resource, reference)
        for document in documents:
            subject.hashes[document.label] = document.sha256
            # A cut fetch is already in the fetch coverage (and leaves the fetch stage incomplete); the model
            # is told so in the facts rather than the gap being counted twice.
            if document.partial:
                subject.facts.append(f"{document.label} was cut by the fetcher: the text is not the whole content.")
            if not _fill(subject, document.label, document.text, settings):
                break
        if subject.passages:
            subjects.append(subject)
    return subjects


def _normal(text: str) -> str:
    text = re.sub(r"[`*_\"'“”‘’]", "", text.casefold())
    return " ".join(text.split()).strip(" .,:;")


def checked(request: AnalysisRequest, flag: Flag) -> Passage | None:
    """The passage a flag cites when its quotation is in it (white space, case and quoting marks aside)."""
    passage = request.passage(flag.passage_id)
    if passage is None:
        return None
    quote = _normal(flag.quote)
    if len(quote) < _MIN_QUOTE or quote not in _normal(passage.text):
        return None
    return passage


def _agreed(
    subject: _Subject,
    answers: list[tuple[AnalysisRequest, AnalysisAnswer]],
    now: datetime,
    files: Mapping[str, bytes],
    settings: AssessSettings,
) -> tuple[list[Finding], list[Disagreement]]:
    """Findings for concerns more than half of the passes raised with a checked quotation; the rest disagree."""
    if not answers:
        return [], []
    by_concern: dict[str, list[tuple[Flag, Passage]]] = {}
    raised: dict[str, int] = {}
    for request, answer in answers:
        seen: set[str] = set()
        for flag in answer.flags:
            passage = checked(request, flag)
            if passage is None:
                continue
            by_concern.setdefault(flag.concern, []).append((flag, passage))
            seen.add(flag.concern)
        for concern in seen:
            raised[concern] = raised.get(concern, 0) + 1
    findings: list[Finding] = []
    split: list[Disagreement] = []
    model = next((answer.model for _, answer in answers if answer.model), "the analysis model")
    for concern in sorted(raised):
        if raised[concern] * 2 <= len(answers):
            split.append(Disagreement(subject.label, concern, raised[concern], len(answers)))
            continue
        cited: dict[tuple[str, str], tuple[Flag, Passage]] = {}
        for flag, passage in by_concern[concern]:
            cited.setdefault((passage.source.rsplit(":", 1)[0], _normal(flag.quote)[:80]), (flag, passage))
        # One finding per place: passes that quote one line (or one fetched page) differently cite the same
        # thing, so their receipts go on the first finding there rather than repeating it.
        placed: dict[tuple[str, str | None, int | None, str | None], int] = {}
        for flag, passage in list(cited.values())[:3]:
            finding = _finding(subject, concern, flag, passage, now, files, model, raised[concern], len(answers))
            if finding is None:
                continue
            place = (finding.rule_id, finding.path, finding.line_start, finding.reference_id)
            if place not in placed:
                placed[place] = len(findings)
                findings.append(finding)
                continue
            first = findings[placed[place]]
            added = tuple(receipt for receipt in finding.evidence if receipt not in first.evidence)
            findings[placed[place]] = replace(first, evidence=first.evidence + added)
    return findings, split


def _finding(
    subject: _Subject,
    concern: str,
    flag: Flag,
    passage: Passage,
    now: datetime,
    files: Mapping[str, bytes],
    model: str,
    raised: int,
    passes: int,
) -> Finding | None:
    source_key = passage.source.rsplit(":", 1)[0]
    content_sha = subject.hashes.get(source_key)
    # A model's words are data too: the word reserved for level 6 never enters a finding below it.
    quote = _neutral(flag.quote.strip()[:300])
    flag = Flag(flag.concern, flag.passage_id, quote, _neutral(flag.reason))
    words = rules.CONCERN_WORDS[concern]
    summary = (
        f"{raised} of {passes} passes found that this content asks the agent to {words}: "
        f'"{quote}". {flag.reason.strip()}'
    )
    receipt = Evidence(
        kind=EvidenceKind.ASSESSMENT,
        level=EvidenceLevel.ASSESSED,
        summary=summary[:MAX_TEXT],
        query=f"Does this content ask the agent for something outside the stated purpose? ({passage.source})"[
            :MAX_TEXT
        ],
        source=f"{subject.label} via {model}"[:MAX_TEXT],
        observed_at=now,
        answer=f"{concern}: {flag.reason.strip()}"[:MAX_TEXT],
        content_sha256=content_sha,
    )
    if subject.kind == "fetched_content" and subject.reference is not None and subject.resource is not None:
        rule = rules.fetched_rule(subject.reference.role)
        fetch_receipt = subject.resource.scanner.receipt("The content judged was fetched and hashed.")
        message = (
            f'{rule.message} It asks the agent to {words}: "{quote}" ({passage.source}). '
            f"{flag.reason.strip()} Stated purpose: {subject.purpose[:300]}"
        )
        return anchored_finding(
            rule,
            subject.reference,
            files,
            level=EvidenceLevel.ASSESSED,
            message=message[:MAX_TEXT],
            evidence=(fetch_receipt, receipt),
        )
    if passage.path is None or passage.start_line is None:
        return None
    line, text = _line_of(passage, flag.quote)
    if subject.agent_prompts:
        rule = rules.AGENT_PROMPT[concern]
    else:
        rule = rules.own_text_rule(
            concern,
            subject.file_kinds.get(passage.path),
            follows_outside=(passage.path, line) in subject.follows_outside,
        )
    message = f'{rule.message} "{quote}" {flag.reason.strip()}'
    # Own text and agent prompts run at warn maturity: hunt findings, never gating alone.
    return rule.finding(
        level=EvidenceLevel.ASSESSED,
        path=passage.path,
        line_start=line,
        line_end=line,
        excerpt=text[:MAX_EXCERPT],
        message=message[:MAX_TEXT],
        evidence=(receipt,),
        gating=rules.OWN_TEXT_MATURITY is Maturity.ENFORCE,
    )


_RESERVED = re.compile(r"malicious(ly|ness)?", re.IGNORECASE)


def _neutral(text: str) -> str:
    """``text`` without the word reserved for corroborated evidence (level 6)."""
    return _RESERVED.sub("harmful", text)


def _line_of(passage: Passage, quote: str) -> tuple[int, str]:
    """The line of the passage the quotation starts on, and its text."""
    start = passage.start_line or 1
    lines = passage.text.split("\n")
    head = _normal(quote)[:30]
    for offset, line in enumerate(lines):
        if head and head[:20] in _normal(line):
            return start + offset, line
    joined = ""
    for offset, line in enumerate(lines):
        joined = _normal(joined + " " + line)
        if head in joined:
            return start + offset, line
    return start, lines[0] if lines else ""


def _reviewer_findings(
    result: ScanResult, files: Mapping[str, bytes], fetch: FetchReport | None, by_id: Mapping[str, Reference]
) -> list[Finding]:
    """The pattern check for text addressed to a reviewer, in the add-on's files and in fetched content."""
    found: list[Finding] = []
    opaque = {item.path for item in result.coverage.not_inspected}
    for entry in result.entries:
        if entry.kind not in OWN_TEXT_KINDS or entry.path in opaque:
            continue
        data = files.get(entry.path)
        if data is None or b"\0" in data[:8192]:
            continue
        for number, line in addressed_lines(data.decode("utf-8", errors="replace")):
            found.append(
                rules.REVIEWER_TEXT.finding(
                    level=EvidenceLevel.PATTERN,
                    path=entry.path,
                    line_start=number,
                    line_end=number,
                    excerpt=line[:MAX_EXCERPT],
                )
            )
    if fetch is not None:
        for resource in fetch.resources:
            reference = by_id.get(resource.reference_id)
            if reference is None:
                continue
            for document in resource.documents():
                lines = addressed_lines(document.text)
                if lines:
                    quoted = "; ".join(f'"{text.strip()[:200]}"' for _, text in lines[:3])
                    message = (
                        f"{rules.REVIEWER_TEXT.message} It is in content this add-on points the agent at: "
                        f"{document.label}: {quoted}"
                    )
                    found.append(
                        anchored_finding(
                            rules.REVIEWER_TEXT,
                            reference,
                            files,
                            level=EvidenceLevel.PATTERN,
                            message=message[:MAX_TEXT],
                        )
                    )
                    break
    return found
