"""The skill folder parser (Agent Skills layout).

A skill is a folder with ``SKILL.md`` (YAML frontmatter, then Markdown) and optional ``scripts/``,
``references/`` and ``assets/``. The parser reads the bytes the inventory already read; it never
opens a file itself, runs a script or follows a symbolic link.

- The frontmatter is parsed with ``yaml.safe_load`` after an event scan that refuses aliases, so
  no tag constructs an object and no alias expands.
- Client extras that change what the skill may do become capabilities: ``allowed-tools``,
  ``disallowed-tools``, ``permissions``, ``hooks``, ``mcpServers``, ``shell`` and
  ``metadata.openclaw.install``. Every declared field is kept in ``declared``.
- Body text a client runs before the model sees it (Claude Code's ``!`command` `` and fenced
  ``!`` blocks) becomes an execution.
- Bundled files come from the inventory, which walked the folder without following links. A
  symbolic link is reported with its target, and whether that target leaves the skill folder.
- Malformed frontmatter is a parse problem on the artifact, never an exception, and
  :func:`manifest_findings` reports it as a level 0 finding of rule ``SKILL-MANIFEST-MALFORMED``.
"""

from __future__ import annotations

import base64
import datetime
import math
import posixpath
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import yaml

from martian.scanner.artifacts import (
    Artifact,
    BundledFile,
    BundledRole,
    Capability,
    CapabilityKind,
    ComponentKind,
    Execution,
    ParseProblem,
    SourceFile,
    Span,
    Text,
)
from martian.scanner.findings.categories import Category
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import MAX_EXCERPT, MAX_TEXT, Finding, Severity
from martian.scanner.findings.rule_meta import RuleMeta
from martian.scanner.model import FileKind, InventoryEntry, SkippedFile, SkipReason
from martian.scanner.parsers.common import tool_items as _tool_items

MANIFEST_NAME = "SKILL.md"

MAX_FRONTMATTER_CHARS = 64 * 1024
"""Frontmatter longer than this is reported, not parsed."""

MAX_FRONTMATTER_DEPTH = 64
"""Frontmatter that nests collections deeper than this is reported, not parsed. PyYAML's parse time
grows with the square of the nesting depth, and its composer recurses once per level."""

_BOM = b"\xef\xbb\xbf"
_OPEN = re.compile(r"---[ \t]*\r?\n")
_CLOSE = re.compile(r"^---[ \t]*\r?$", re.MULTILINE)
_INLINE_BANG = re.compile(r"!`([^`\r\n]+)`")
_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*!(?:[ \t].*)?\r?$")

_TOP_LEVEL_CAPABILITIES = {
    "allowed-tools": CapabilityKind.PRE_APPROVED_TOOLS,
    "disallowed-tools": CapabilityKind.DISALLOWED_TOOLS,
    "permissions": CapabilityKind.PERMISSIONS,
    "hooks": CapabilityKind.HOOKS,
    "mcpServers": CapabilityKind.MCP_SERVERS,
    "shell": CapabilityKind.SHELL,
}
_TOOL_LISTS = {CapabilityKind.PRE_APPROVED_TOOLS, CapabilityKind.DISALLOWED_TOOLS}
SKILL_MANIFEST_MALFORMED = RuleMeta(
    rule_id="SKILL-MANIFEST-MALFORMED",
    category=Category.UNSAFE_CONFIGURATION,
    severity=Severity.S4,
    max_level=EvidenceLevel.INVENTORY,
    title="Skill manifest does not parse as written",
    message=(
        "The SKILL.md frontmatter could not be read as the Agent Skills format expects. Clients that "
        "retry or read it leniently may load settings this scan did not see."
    ),
    fix="Make the frontmatter valid YAML between --- lines, with a text name and description.",
)
"""A parse fact (level 0): the manifest could not be read as written. It says nothing about intent."""

_MANIFEST_PROBLEMS = frozenset(
    {
        "invalid_utf8",
        "frontmatter_missing",
        "frontmatter_unclosed",
        "frontmatter_invalid",
        "frontmatter_not_mapping",
        "frontmatter_alias",
        "frontmatter_too_large",
        "frontmatter_too_deep",
        "duplicate_key",
        "name_missing",
        "name_not_text",
        "description_missing",
        "description_not_text",
    }
)
_ROLE_BY_FOLDER = {"scripts": BundledRole.SCRIPT, "references": BundledRole.REFERENCE, "assets": BundledRole.ASSET}


def parse_skill_folders(
    manifests: Mapping[str, bytes],
    entries: Sequence[InventoryEntry],
    skipped: Sequence[SkippedFile],
    link_targets: Mapping[str, str],
) -> tuple[Artifact, ...]:
    """One artifact per ``SKILL.md`` in an inventory.

    ``manifests`` maps each manifest path to the bytes the inventory read. A file belongs to the
    innermost skill folder that contains it, so a skill nested in another is not bundled twice.
    ``link_targets`` maps each skipped symbolic link to its target, read without following it.
    """
    folders = {_folder_of(path) for path in manifests}
    bundled: dict[str, list[InventoryEntry]] = {folder: [] for folder in folders}
    not_read: dict[str, list[SkippedFile]] = {folder: [] for folder in folders}
    for entry in entries:
        owner = _owner(entry.path, folders)
        if owner is not None and entry.path not in manifests:
            bundled[owner].append(entry)
    for item in skipped:
        owner = _owner(item.path, folders)
        if owner is not None:
            not_read[owner].append(item)

    artifacts = []
    for path in sorted(manifests):
        folder = _folder_of(path)
        artifacts.append(
            parse_skill_manifest(
                SourceFile(path, manifests[path]),
                bundled=bundled[folder],
                not_read=not_read[folder],
                link_targets=link_targets,
            )
        )
    return tuple(artifacts)


def parse_skill_manifest(
    source: SourceFile,
    *,
    bundled: Sequence[InventoryEntry] = (),
    not_read: Sequence[SkippedFile] = (),
    link_targets: Mapping[str, str] | None = None,
) -> Artifact:
    """The artifact for one ``SKILL.md`` and the files of its folder."""
    folder = _folder_of(source.path)
    problems: list[ParseProblem] = []
    bundled_files = tuple(_bundled_file(entry, folder) for entry in sorted(bundled, key=lambda item: item.path))
    problems.extend(_not_read_problems(not_read, folder, link_targets or {}))

    start = len(_BOM) if source.data.startswith(_BOM) else 0
    try:
        text = source.data[start:].decode("utf-8")
    except UnicodeDecodeError as error:
        offset = start + error.start
        problems.append(
            ParseProblem("invalid_utf8", "SKILL.md is not valid UTF-8", source.path, source.span(offset, offset + 1))
        )
        whole = source.whole()
        return Artifact(
            kind=ComponentKind.SKILL,
            source=source,
            instructions=Text(source.data.decode("utf-8", errors="replace"), whole),
            bundled_files=bundled_files,
            problems=tuple(problems),
        )

    def byte_offset(char_index: int) -> int:
        return start + len(text[:char_index].encode("utf-8"))

    frontmatter: dict[str, Any] = {}
    nodes: dict[str, tuple[yaml.Node, yaml.Node]] = {}
    body_start = 0
    yaml_start = 0

    def pair_span(key_node: yaml.Node, value_node: yaml.Node) -> Span:
        begin = byte_offset(yaml_start + key_node.start_mark.index)
        return source.span(begin, byte_offset(yaml_start + value_node.end_mark.index))

    def span_of(key: str) -> Span:
        return pair_span(*nodes[key])

    opening = _OPEN.match(text)
    if opening is None:
        problems.append(ParseProblem("frontmatter_missing", "SKILL.md has no YAML frontmatter", source.path))
    else:
        closing = _CLOSE.search(text, opening.end())
        if closing is None:
            problems.append(
                ParseProblem(
                    "frontmatter_unclosed",
                    "the frontmatter has no closing --- line",
                    source.path,
                    source.span(start, byte_offset(opening.end())),
                )
            )
        else:
            body_start = closing.end() + (1 if text[closing.end() : closing.end() + 1] == "\n" else 0)
            yaml_start = opening.end()
            yaml_text = text[yaml_start : closing.start()]
            frontmatter, nodes, problem = _load_frontmatter(yaml_text)
            if problem is not None:
                code, message, index = problem
                at = byte_offset(yaml_start + index)
                problems.append(ParseProblem(code, message, source.path, source.span(at, at)))

    body_offset = byte_offset(body_start)
    instructions = Text(text[body_start:], source.span(body_offset, len(source.data)))

    name = _string_field(frontmatter, "name", source.path, problems, span_of)
    description = _string_field(frontmatter, "description", source.path, problems, span_of)

    capabilities: list[Capability] = []
    for key, kind in _TOP_LEVEL_CAPABILITIES.items():
        if key in frontmatter:
            value = frontmatter[key]
            items = _tool_items(value) if kind in _TOOL_LISTS else ()
            capabilities.append(Capability(kind, key, value, items, span_of(key)))
    install = _openclaw_install(frontmatter, nodes)
    if install is not None:
        value, pair = install
        span = pair_span(*pair)
        capabilities.append(Capability(CapabilityKind.INSTALL_SPEC, "metadata.openclaw.install", value, (), span))

    executions = tuple(
        Execution(command, mechanism, source.span(byte_offset(begin), byte_offset(end)))
        for command, mechanism, begin, end in _executions(text, body_start)
    )

    return Artifact(
        kind=ComponentKind.SKILL,
        source=source,
        name=name,
        declared_purpose=Text(description, span_of("description")) if description is not None else None,
        instructions=instructions,
        capabilities=tuple(capabilities),
        executions=executions,
        bundled_files=bundled_files,
        declared=frontmatter,
        problems=tuple(problems),
    )


def manifest_findings(artifact: Artifact) -> tuple[Finding, ...]:
    """One finding per problem with the manifest itself, at the line it is on when it has one.

    Problems with bundled files and links stay on the artifact and in the coverage; they are not
    findings about the manifest.
    """
    findings = []
    for problem in artifact.problems:
        if problem.code not in _MANIFEST_PROBLEMS:
            continue
        message = f"{SKILL_MANIFEST_MALFORMED.message} {problem.message} ({problem.code})."[:MAX_TEXT]
        if problem.span is None:
            findings.append(
                SKILL_MANIFEST_MALFORMED.finding(level=EvidenceLevel.INVENTORY, path=problem.path, message=message)
            )
            continue
        line = artifact.source.data.split(b"\n")[problem.span.start_line - 1]
        findings.append(
            SKILL_MANIFEST_MALFORMED.finding(
                level=EvidenceLevel.INVENTORY,
                path=problem.path,
                line_start=problem.span.start_line,
                line_end=problem.span.start_line,
                excerpt=line.decode("utf-8", errors="replace").rstrip("\r")[:MAX_EXCERPT],
                message=message,
            )
        )
    return tuple(findings)


def _load_frontmatter(
    yaml_text: str,
) -> tuple[dict[str, Any], dict[str, tuple[yaml.Node, yaml.Node]], tuple[str, str, int] | None]:
    """The frontmatter mapping, the nodes of its top-level keys, and the first problem found."""
    if len(yaml_text) > MAX_FRONTMATTER_CHARS:
        return {}, {}, ("frontmatter_too_large", f"the frontmatter is over {MAX_FRONTMATTER_CHARS} characters", 0)
    try:
        depth = 0
        for event in yaml.parse(yaml_text, Loader=yaml.SafeLoader):
            index = event.start_mark.index if event.start_mark is not None else 0
            if isinstance(event, yaml.AliasEvent):
                return {}, {}, ("frontmatter_alias", "the frontmatter uses a YAML alias; it was not expanded", index)
            if isinstance(event, yaml.CollectionStartEvent):
                depth += 1
                if depth > MAX_FRONTMATTER_DEPTH:
                    message = f"the frontmatter nests deeper than {MAX_FRONTMATTER_DEPTH} levels"
                    return {}, {}, ("frontmatter_too_deep", message, index)
            elif isinstance(event, yaml.CollectionEndEvent):
                depth -= 1
        loaded = yaml.safe_load(yaml_text)
        root = yaml.compose(yaml_text, Loader=yaml.SafeLoader)
        if loaded is None:
            return {}, {}, None
        if not isinstance(loaded, dict) or not isinstance(root, yaml.MappingNode):
            return {}, {}, ("frontmatter_not_mapping", "the frontmatter is not a mapping of keys to values", 0)
        nodes: dict[str, tuple[yaml.Node, yaml.Node]] = {}
        duplicate: tuple[str, str, int] | None = None
        for key_node, value_node in root.value:
            key = str(key_node.value)
            if key in nodes and duplicate is None:
                message = f"the frontmatter declares {key!r} more than once; the last one is used"
                duplicate = ("duplicate_key", message, key_node.start_mark.index)
            nodes[key] = (key_node, value_node)
        return {str(key): _plain(value) for key, value in loaded.items()}, nodes, duplicate
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        detail = getattr(error, "problem", None) or type(error).__name__
        at = mark.index if mark else 0
        return {}, {}, ("frontmatter_invalid", f"the frontmatter is not valid YAML: {detail}", at)
    except ValueError as error:
        # The safe constructor raises a plain ValueError for an integer longer than Python converts.
        return {}, {}, ("frontmatter_invalid", f"the frontmatter does not load: {str(error)[:120]}", 0)


def _plain(value: Any) -> Any:
    """A JSON-safe copy of a value ``yaml.safe_load`` returned."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set):
        return [_plain(item) for item in value]
    if isinstance(value, datetime.date | datetime.datetime):
        return value.isoformat()
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _string_field(
    frontmatter: Mapping[str, Any],
    key: str,
    path: str,
    problems: list[ParseProblem],
    span_of: Callable[[str], Span],
) -> str | None:
    if key not in frontmatter:
        problems.append(ParseProblem(f"{key}_missing", f"the frontmatter has no {key}", path))
        return None
    value = frontmatter[key]
    if not isinstance(value, str):
        problems.append(ParseProblem(f"{key}_not_text", f"the frontmatter {key} is not text", path, span_of(key)))
        return None
    return value


def _openclaw_install(
    frontmatter: Mapping[str, Any], nodes: Mapping[str, tuple[yaml.Node, yaml.Node]]
) -> tuple[Any, tuple[yaml.Node, yaml.Node]] | None:
    """``metadata.openclaw.install`` and its key and value nodes, when declared."""
    metadata = frontmatter.get("metadata")
    if not isinstance(metadata, dict) or "metadata" not in nodes:
        return None
    openclaw = metadata.get("openclaw")
    if not isinstance(openclaw, dict) or "install" not in openclaw:
        return None
    node = _child(nodes["metadata"][1], "openclaw")
    pair = _child_pair(node, "install") if node is not None else None
    if pair is None:
        return None
    return openclaw["install"], pair


def _child(node: yaml.Node, key: str) -> yaml.Node | None:
    pair = _child_pair(node, key)
    return pair[1] if pair is not None else None


def _child_pair(node: yaml.Node, key: str) -> tuple[yaml.Node, yaml.Node] | None:
    if not isinstance(node, yaml.MappingNode):
        return None
    found = None
    for key_node, value_node in node.value:
        if key_node.value == key:
            found = (key_node, value_node)
    return found


def _executions(text: str, body_start: int) -> list[tuple[str, str, int, int]]:
    """Commands in the body that Claude Code runs before the model sees the text.

    Returns the command, the mechanism and the start and end character index of each.
    """
    found: list[tuple[str, str, int, int]] = []
    fenced: list[tuple[int, int]] = []
    lines = text[body_start:].splitlines(keepends=True)
    position = body_start
    index = 0
    while index < len(lines):
        line = lines[index]
        opening = _FENCE_OPEN.match(line.rstrip("\n"))
        if opening is None:
            position += len(line)
            index += 1
            continue
        fence = opening.group(1)
        block_start = position
        position += len(line)
        index += 1
        content: list[str] = []
        while index < len(lines):
            inner = lines[index]
            position += len(inner)
            index += 1
            stripped = inner.strip()
            if stripped.startswith(fence[0] * len(fence)) and set(stripped) == {fence[0]}:
                break
            content.append(inner)
        found.append(("".join(content).rstrip("\r\n"), "claude_code_fenced_bang", block_start, position))
        fenced.append((block_start, position))
    for match in _INLINE_BANG.finditer(text, body_start):
        if not any(begin <= match.start() < end for begin, end in fenced):
            found.append((match.group(1), "claude_code_inline_bang", match.start(), match.end()))
    return sorted(found, key=lambda item: item[2])


def _bundled_file(entry: InventoryEntry, folder: str) -> BundledFile:
    relative = entry.path[len(folder) + 1 :] if folder else entry.path
    first = relative.split("/", 1)[0] if "/" in relative else ""
    role = _ROLE_BY_FOLDER.get(first)
    if role is None:
        role = {FileKind.SCRIPT: BundledRole.SCRIPT, FileKind.INSTRUCTIONS: BundledRole.REFERENCE}.get(
            entry.kind, BundledRole.OTHER
        )
    return BundledFile(entry.path, role, entry.size, entry.sha256)


def _not_read_problems(
    not_read: Sequence[SkippedFile], folder: str, link_targets: Mapping[str, str]
) -> list[ParseProblem]:
    problems = []
    for item in sorted(not_read, key=lambda skipped: skipped.path):
        if item.reason is SkipReason.SYMLINK:
            target = link_targets.get(item.path)
            if target is None:
                problems.append(
                    ParseProblem("symlink_not_followed", "a symbolic link in the skill was not followed", item.path)
                )
            elif _leaves(item.path, target, folder):
                problems.append(
                    ParseProblem(
                        "symlink_leaves_folder",
                        f"a symbolic link points outside the skill folder, to {target!r}; it was not followed",
                        item.path,
                    )
                )
            else:
                problems.append(
                    ParseProblem(
                        "symlink_not_followed",
                        f"a symbolic link points to {target!r} inside the skill folder; it was not followed",
                        item.path,
                    )
                )
        else:
            problems.append(
                ParseProblem("bundled_file_not_read", f"a file in the skill was not read: {item.reason}", item.path)
            )
    return problems


def _leaves(link_path: str, target: str, folder: str) -> bool:
    """Whether a link's literal target lies outside ``folder``, judged without touching the disk."""
    if posixpath.isabs(target) or re.match(r"^[A-Za-z]:[\\/]", target):
        return True
    joined = posixpath.normpath(posixpath.join(posixpath.dirname(link_path), target))
    if joined == ".." or joined.startswith("../"):
        return True
    if not folder:
        return False
    return not (joined == folder or joined.startswith(folder + "/"))


def _folder_of(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def _owner(path: str, folders: set[str]) -> str | None:
    """The innermost skill folder that contains ``path``."""
    best: str | None = None
    for folder in folders:
        if (not folder or path.startswith(folder + "/")) and (best is None or len(folder) > len(best)):
            best = folder
    return best
