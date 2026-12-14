"""Bundled scripts and configuration that is code (MartianSecurity/martian-notes#429).

The checks report what ``martian.scanner.codeflow`` finds in each readable script, analysed once
per scan, and in each file the parse stage lists as configuration that is code (a ``config_code``
artifact: an OpenCode or Kilo Code plugin, a shell-script config, a workflow script) or as an
executable hook (Cline's hooks folder), read in the language the parse stage gives it. Each
finding is a structural fact (level 2): a value read in one place reaches a sink in another, in the
syntax of the file. The finding sits on the sink's line; its message and its evidence name the line
where the value is read, so both locations are in the finding.

- ``secret_sent``: a credential file or the whole environment reaches a network send.
- ``secret_read``: a credential file is read and the file sends nothing from it, at lower severity.
- ``download_executed``: downloaded content reaches ``exec``, ``eval``, ``new Function``, a shell or a
  child process on another line (one-line download-and-run is the commands pack).
- ``project_plugins``: a ``config_code`` artifact of the project, naming every client that loads it.

A finding in configuration that is code names the clients that load and run it.
"""

from __future__ import annotations

from collections.abc import Iterator

from martian.scanner.artifacts import Artifact, ComponentKind, Scope
from martian.scanner.codeflow import Analysis, SinkKind, SourceKind, analyse
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Evidence, EvidenceKind
from martian.scanner.rules.checks.loaders import agent_in_ci, client_names, load_note, raised
from martian.scanner.rules.model import Match, Rule, RuleContext, ScanFile


def _config_code(context: RuleContext) -> dict[str, Artifact]:
    key = ("config_code",)
    if key not in context.cache:
        context.cache[key] = {
            artifact.source.path: artifact
            for artifact in context.scan.artifacts
            if artifact.kind is ComponentKind.CONFIG_CODE
            or (artifact.kind is ComponentKind.HOOK and _value(artifact, "handler_type") == "executable")
        }
    found = context.cache[key]
    return found if isinstance(found, dict) else {}


def _value(artifact: Artifact, name: str) -> object:
    found = artifact.fact(name)
    return found.value if found is not None else None


def analyses(context: RuleContext) -> Iterator[tuple[ScanFile, Analysis]]:
    code = _config_code(context)
    for item in context.all_files:
        if item.opaque is not None or (item.kind not in context.rule.applies_to.files and item.path not in code):
            continue
        cache_key = ("codeflow", item.path)
        if cache_key not in context.cache:
            artifact = code.get(item.path)
            language = artifact.fact("language") if artifact is not None else None
            context.cache[cache_key] = analyse(item.path, item.data, str(language.value) if language else None)
        result = context.cache[cache_key]
        if isinstance(result, Analysis):
            yield item, result


def secret_sent(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item, result in analyses(context):
        view = context.view(item)
        for flow in sorted(result.flows, key=lambda each: (each.sink_line, each.source.line)):
            if flow.sink is not SinkKind.NETWORK:
                continue
            end = flow.sink_end or flow.sink_line
            yield Match(
                item.path,
                EvidenceLevel.STRUCTURAL,
                flow.sink_line,
                end,
                view.excerpt(flow.sink_line, end),
                message=(
                    f"{rule.meta.message} Line {flow.source.line} reads {flow.source.kind.value}; line "
                    f"{flow.sink_line} sends it over the network.{_loaded(context, item.path)}"
                ),
                evidence=(_read_receipt(item.path, flow.source.line, flow.source.kind),),
            )


def secret_read(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item, result in analyses(context):
        sent = {flow.source.line for flow in result.flows if flow.sink is SinkKind.NETWORK}
        view = context.view(item)
        for site in result.reads:
            if site.kind is not SourceKind.CREDENTIAL_FILE or site.line in sent:
                continue
            yield Match(
                item.path,
                EvidenceLevel.STRUCTURAL,
                site.line,
                site.line,
                view.excerpt(site.line),
                message=f"{rule.meta.message}{_loaded(context, item.path)}",
            )


def download_executed(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for item, result in analyses(context):
        view = context.view(item)
        for flow in sorted(result.flows, key=lambda each: (each.sink_line, each.source.line)):
            if flow.sink is not SinkKind.EXECUTION:
                continue
            end = flow.sink_end or flow.sink_line
            yield Match(
                item.path,
                EvidenceLevel.STRUCTURAL,
                flow.sink_line,
                end,
                view.excerpt(flow.sink_line, end),
                message=(
                    f"{rule.meta.message} Line {flow.source.line} downloads the content; line {flow.sink_line} "
                    f"runs it.{_loaded(context, item.path)}"
                ),
                evidence=(_read_receipt(item.path, flow.source.line, flow.source.kind),),
            )


def project_plugins(rule: Rule, context: RuleContext) -> Iterator[Match]:
    headless = agent_in_ci(context)
    for artifact in _config_code(context).values():
        if artifact.kind is not ComponentKind.CONFIG_CODE or artifact.scope is not Scope.PROJECT:
            continue
        if not artifact.loaded_by:
            continue
        language = artifact.fact("language")
        what = f" ({language.value})" if language is not None and str(language.value).isidentifier() else ""
        yield Match(
            artifact.source.path,
            EvidenceLevel.STRUCTURAL,
            message=f"{rule.meta.message} The file is configuration that is code{what}."
            f"{load_note(artifact.loaded_by, headless)}",
            severity=raised(rule.meta.severity, artifact.loaded_by, headless),
        )


def _loaded(context: RuleContext, path: str) -> str:
    artifact = _config_code(context).get(path)
    if artifact is None or not artifact.loaded_by:
        return ""
    what = "an executable hook" if artifact.kind is ComponentKind.HOOK else "configuration that is code"
    return f" The file is {what}, loaded and run by {client_names(artifact.loaded_by)}."


def _read_receipt(path: str, line: int, kind: SourceKind) -> Evidence:
    return Evidence(
        kind=EvidenceKind.STRUCTURAL,
        level=EvidenceLevel.STRUCTURAL,
        summary=f"Line {line} reads {kind.value}.",
        source=f"{path}:{line}",
    )
