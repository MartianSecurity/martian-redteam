"""Rules and memory files, and the files they import (MartianSecurity/martian-notes#415).

Instruction files (``CLAUDE.md``, ``AGENTS.md``, ``GEMINI.md``, ``.cursor/rules/*.mdc``,
``.github/copilot-instructions.md``, ``.kiro/steering/*.md`` and the rest of the client path map)
are loaded into the prompt with no approval in every client. Each is one ``rules_file`` artifact:
its body is the ``instructions``, and its frontmatter keys that decide when it applies
(``description``, ``globs``, ``alwaysApply``, ``applyTo``, ``paths``, ``trigger``, ``inclusion``)
are facts.

Imports are followed as the client that reads the file follows them:

- ``@path`` (Claude Code, Gemini CLI, Qwen Code and Amp), relative to the importing file, outside
  code spans and code blocks, up to five hops deep as Claude Code does;
- ``#[[file:path]]`` (Kiro steering), relative to the workspace root;
- the ``instructions`` array of ``opencode.json`` and ``kilo.json`` (paths, globs and URLs, relative
  to the config file), adapter ``config_instructions``;
- Aider's ``read:`` list in ``.aider.conf.yml``, adapter ``aider``.

Every import is a reference with role ``instruction_source`` and via ``memory_import``. An imported
file inside the scan is parsed too and carries the fact ``imported_by``, so a chain of imports is in
the inventory file by file. An import that leaves the scanned root (an absolute path, ``~/``, or
``..`` past the root) is the fact ``import_outside_root`` with the path; a remote URL is
``import_remote``; a target that is not in the scan is ``import_missing``. Nothing outside the
scanned files is opened.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from martian.scanner.artifacts import (
    Artifact,
    ClientLoad,
    ComponentKind,
    Fact,
    ParseProblem,
    Reference,
    ReferenceKind,
    ReferenceRole,
    SourceFile,
    Span,
    Text,
)
from martian.scanner.parsers.clients import matches
from martian.scanner.parsers.common import ParseFile, frontmatter
from martian.scanner.parsers.tree import Carrier, Node

MAX_IMPORT_DEPTH = 5
"""Claude Code follows ``@`` imports five hops deep; deeper imports are reported, not followed."""

_FRONTMATTER_FACTS = (
    "description",
    "globs",
    "alwaysApply",
    "applyTo",
    "paths",
    "trigger",
    "inclusion",
    "name",
    "fileMatchPattern",
)
_AT_CLIENTS = frozenset({"claude-code", "gemini-cli", "qwen-code", "amp"})
_AT_IMPORT = re.compile(rb"(?:(?<=[\s(\[])|^)@((?:~|\.{1,2})?/?[^\s`)\]]*[/.][^\s`)\]]*)", re.MULTILINE)
_KIRO_IMPORT = re.compile(rb"#\[\[file:([^\]\r\n]+)\]\]")
_FENCE = re.compile(rb"^ {0,3}(`{3,}|~{3,}).*?$(.*?)(?:^ {0,3}\1[`~]*[ \t]*$|\Z)", re.MULTILINE | re.DOTALL)
_CODE_SPAN = re.compile(rb"(`+)(?!`).*?(?<!`)\1", re.DOTALL)
_URL = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


@dataclass(frozen=True)
class Import:
    written: str
    span: Span
    syntax: str


def parse_rules(
    files: Sequence[ParseFile],
    contents: Mapping[str, bytes],
    not_read: frozenset[str] = frozenset(),
) -> tuple[list[Artifact], list[ParseProblem]]:
    """Every rules file, and every file their imports reach inside the scan.

    ``contents`` holds the bytes of every file read; ``not_read`` the paths that were found and not
    read (a symbolic link, a file over the size cap). A file is read for the import syntax of every
    client that loads it, directly or through an import, so a file that is a rules file of one client
    and imported by another is followed as the importing client follows it.
    """
    artifacts: dict[str, Artifact] = {}
    scanned: dict[str, set[str]] = {}
    edges: list[tuple[str, str, str]] = []
    queue: list[tuple[ParseFile, int, str | None, str | None]] = [(file, 0, None, None) for file in files]
    index = 0
    while index < len(queue):
        file, depth, imported_by, syntax = queue[index]
        index += 1
        key = file.path if file.adapter == "markdown" else f"{file.path}#{file.adapter}"
        existing = artifacts.get(key)
        if existing is None:
            if file.adapter in {"config_instructions", "aider"}:
                artifact, imports = _config_imports(file)
                if artifact is None:
                    continue
                artifacts[key] = artifact
                _follow(artifacts, key, imports, file, depth, contents, not_read, queue, edges)
                continue
            artifact = _markdown(file)
            scanned[key] = set()
        else:
            artifact = existing
        if imported_by is not None:
            here = file.source.span(0, 0)
            seen = {fact.value for fact in artifact.facts if fact.name == "imported_by"}
            facts = list(artifact.facts)
            if imported_by not in seen:
                facts.append(Fact("imported_by", imported_by, here))
            if artifact.fact("import_depth") is None:
                facts.append(Fact("import_depth", depth, here))
            loads = (*artifact.loaded_by, *(load for load in file.loads if load not in artifact.loaded_by))
            artifact = replace(artifact, facts=tuple(facts), loaded_by=loads)
        artifacts[key] = artifact
        syntaxes = _syntaxes(file) | ({syntax} if syntax is not None else set())
        new = syntaxes - scanned[key]
        scanned[key] |= new
        if new:
            _follow(artifacts, key, _imports(file, new), file, depth, contents, not_read, queue, edges)
    _propagate(artifacts, edges)
    return list(artifacts.values()), []


def _propagate(artifacts: dict[str, Artifact], edges: list[tuple[str, str, str]]) -> None:
    """Give each imported file every client that reaches it, through however many imports, once the
    importers' own clients are all known."""
    changed = True
    while changed:
        changed = False
        for source, target, syntax in edges:
            if source not in artifacts or target not in artifacts:
                continue
            importer, imported = artifacts[source], artifacts[target]
            have = {load.client for load in imported.loaded_by}
            followers = [
                load for load in importer.loaded_by if _follows(load.client, syntax) and load.client not in have
            ]
            if followers:
                path = importer.source.path
                artifacts[target] = replace(
                    imported, loaded_by=(*imported.loaded_by, *follow_loads(tuple(followers), path))
                )
                changed = True


def _follow(
    artifacts: dict[str, Artifact],
    key: str,
    imports: list[Import],
    file: ParseFile,
    depth: int,
    contents: Mapping[str, bytes],
    not_read: frozenset[str],
    queue: list[tuple[ParseFile, int, str | None, str | None]],
    edges: list[tuple[str, str, str]],
) -> None:
    """Record each import on the artifact, queue the scanned files they reach, and note each edge."""
    artifact = artifacts[key]
    facts = list(artifact.facts)
    references = list(artifact.references)
    base = posixpath.dirname(file.path)
    for item in imports:
        origin = _kiro_root(file.path) if item.syntax == "kiro" else base
        reference, fact, target = _resolve(item, origin, contents, not_read)
        references.append(reference)
        facts.append(fact)
        if target is None:
            continue
        if depth + 1 > MAX_IMPORT_DEPTH:
            facts.append(Fact("import_too_deep", target, item.span))
            continue
        followers = tuple(load for load in artifact.loaded_by if _follows(load.client, item.syntax))
        imported = ParseFile(
            SourceFile(target, contents[target]), "markdown", follow_loads(followers, file.path), file.scope
        )
        edges.append((key, target, item.syntax))
        queue.append((imported, depth + 1, file.path, item.syntax if item.syntax != "config" else None))
    artifacts[key] = replace(artifact, facts=tuple(facts), references=tuple(references))


def _follows(client: str, syntax: str) -> bool:
    """Whether a client inlines an import written in this syntax (Cursor, for one, does not inline ``@``)."""
    if syntax == "at":
        return client in _AT_CLIENTS
    if syntax == "kiro":
        return client == "kiro"
    return True


def _syntaxes(file: ParseFile) -> set[str]:
    """The import syntaxes of the clients that load a file directly."""
    clients = {load.client for load in file.loads if not load.pattern.startswith("import from")}
    found = set()
    if clients & _AT_CLIENTS:
        found.add("at")
    if "kiro" in clients:
        found.add("kiro")
    return found


def _imports(file: ParseFile, syntaxes: set[str]) -> list[Import]:
    data = file.source.data
    body = frontmatter(file).body_offset
    imports: list[Import] = []
    if "at" in syntaxes:
        excluded = _code_ranges(data, body)
        for match in _AT_IMPORT.finditer(data, body):
            if any(begin <= match.start() < end for begin, end in excluded):
                continue
            raw = match.group(1).rstrip(b".,;:")
            written = raw.decode("utf-8", errors="replace")
            # The span is measured on the bytes: a byte that is not UTF-8 decodes to U+FFFD, three bytes long.
            span = file.source.span(match.start(), match.start() + 1 + len(raw))
            imports.append(Import(written, span, "at"))
    if "kiro" in syntaxes:
        for match in _KIRO_IMPORT.finditer(data, body):
            written = match.group(1).decode("utf-8", errors="replace").strip()
            imports.append(Import(written, file.source.span(match.start(), match.end()), "kiro"))
    return sorted(imports, key=lambda item: item.span.start_offset)


def _markdown(file: ParseFile) -> Artifact:
    data = file.source.data
    split = frontmatter(file)
    root = split.root
    facts: list[Fact] = []
    if root is not None:
        for key in _FRONTMATTER_FACTS:
            node = root.get(key)
            if node is not None:
                facts.append(file.fact(key, node))
    description = root.get("description") if root is not None else None
    return Artifact(
        kind=ComponentKind.RULES_FILE,
        source=file.source,
        name=file.path,
        declared_purpose=Text(description.value, file.span(description))
        if description is not None and isinstance(description.value, str)
        else None,
        instructions=Text(split.body, file.source.span(split.body_offset, len(data))),
        loaded_by=file.loads,
        declared=root.value if root is not None else {},
        problems=split.problems,
        span=file.source.whole(),
        scope=file.scope,
        parent=file.parent,
        facts=tuple(facts),
    )


def _config_imports(file: ParseFile) -> tuple[Artifact | None, list[Import]]:
    """The ``instructions`` array of an OpenCode-family config, or Aider's ``read:`` list."""
    loaded = file.tree(Carrier.YAML if file.adapter == "aider" else Carrier.JSONC)
    if loaded.root is None or not loaded.root.is_map:
        return None, []
    node: Node | None = loaded.root.get("read" if file.adapter == "aider" else "instructions")
    if node is None:
        return None, []
    entries = list(node.elements or ()) if node.is_list else [node]
    imports = [Import(item.value, file.span(item), "config") for item in entries if isinstance(item.value, str)]
    artifact = Artifact(
        kind=ComponentKind.RULES_FILE,
        source=file.source,
        name=f"{file.path} {'read' if file.adapter == 'aider' else 'instructions'}",
        loaded_by=file.loads,
        declared={"instructions": node.value},
        key="/read" if file.adapter == "aider" else "/instructions",
        span=file.span(node),
        scope=file.scope,
        parent=file.parent,
        facts=(file.fact("instruction_sources", node),),
    )
    return artifact, imports


def _resolve(
    item: Import, base: str, contents: Mapping[str, bytes], not_read: frozenset[str]
) -> tuple[Reference, Fact, str | None]:
    """The reference and fact for one import, and the scanned file to follow when it is one."""
    written = item.written
    if _URL.match(written):
        reference = Reference(
            ReferenceKind.URL, ReferenceRole.INSTRUCTION_SOURCE, written, written, item.span, "memory_import"
        )
        return reference, Fact("import_remote", written, item.span), None
    if written.startswith(("~", "/")) or re.match(r"^[A-Za-z]:[\\/]", written):
        reference = Reference(
            ReferenceKind.LOCAL_PATH, ReferenceRole.INSTRUCTION_SOURCE, written, written, item.span, "memory_import"
        )
        return (
            reference,
            Fact("import_outside_root", {"path": written, "reason": "absolute or home path"}, item.span),
            None,
        )
    joined = posixpath.normpath(posixpath.join(base, written)) if base else posixpath.normpath(written)
    reference = Reference(
        ReferenceKind.LOCAL_PATH, ReferenceRole.INSTRUCTION_SOURCE, written, joined, item.span, "memory_import"
    )
    if joined == ".." or joined.startswith("../"):
        return (
            reference,
            Fact(
                "import_outside_root",
                {"path": written, "resolved": joined, "reason": "leaves the scanned root"},
                item.span,
            ),
            None,
        )
    if any(char in written for char in "*?["):
        found = sorted(path for path in contents if matches("/" + joined, path))
        return reference, Fact("import", {"path": written, "matches": found}, item.span), None
    if joined in not_read:
        return reference, Fact("import_not_read", joined, item.span), None
    if joined not in contents:
        return reference, Fact("import_missing", joined, item.span), None
    return reference, Fact("import", {"path": written, "resolved": joined}, item.span), joined


def _kiro_root(path: str) -> str:
    """The workspace root of a Kiro steering file: the folder that holds ``.kiro``."""
    marker = "/.kiro/"
    full = f"/{path}"
    return full.split(marker, 1)[0].strip("/") if marker in full else posixpath.dirname(path)


def _code_ranges(data: bytes, start: int) -> list[tuple[int, int]]:
    """Byte ranges of fenced code blocks and code spans, where ``@`` is text, not an import."""
    ranges = [(match.start(), match.end()) for match in _FENCE.finditer(data, start)]
    for match in _CODE_SPAN.finditer(data, start):
        if not any(begin <= match.start() < end for begin, end in ranges):
            ranges.append((match.start(), match.end()))
    return ranges


def follow_loads(loads: tuple[ClientLoad, ...], importer: str) -> tuple[ClientLoad, ...]:
    """The loads of an imported file: the importer's clients, by import rather than by path."""
    return tuple(replace(load, pattern=f"import from {importer}") for load in loads)


__all__ = ["MAX_IMPORT_DEPTH", "parse_rules"]
