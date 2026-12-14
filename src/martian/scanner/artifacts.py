"""The artifact model: one shape for every add-on component a parser reads.

A skill, an MCP server entry, a plugin, a sub-agent, a hook and a rules file reach the pipeline
in different file formats. Each parser turns its format into :class:`Artifact`, so rules and
reference extraction read one shape. Every fact in an artifact carries a :class:`Span` into the
original bytes of the file it came from, so a finding built from it can cite a file and a line.

The model is versioned by :data:`ARTIFACT_MODEL_VERSION`. A change that renames, removes or
changes the meaning of a field raises it.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

ARTIFACT_MODEL_VERSION = 4
"""2: ``Reference`` gained typed kinds and roles, a target, pin state and the dependency chain.
3: ``loaded_by`` holds :class:`ClientLoad` records instead of client names; an artifact gained
``key``, ``span``, ``scope``, ``parent``, ``facts`` and ``permissions``, and the kinds for
marketplaces, MCP tools, prompts and resources, and configuration that is code.
4: the kinds for agent code (MartianSecurity/martian-notes#488): a source file that builds an agent,
a framework in use, an agent, a tool declared in code, a system prompt, another framework component
and an MCP server implemented in code."""


class ComponentKind(StrEnum):
    """The kind of add-on component an artifact describes."""

    SKILL = "skill"
    MCP_SERVER = "mcp_server"
    PLUGIN = "plugin"
    MARKETPLACE = "marketplace"
    SUB_AGENT = "sub_agent"
    COMMAND = "command"
    HOOK = "hook"
    RULES_FILE = "rules_file"
    SETTINGS = "settings"
    MCP_TOOL = "mcp_tool"
    MCP_PROMPT = "mcp_prompt"
    MCP_RESOURCE = "mcp_resource"
    CONFIG_CODE = "config_code"
    """Configuration that is code (a TypeScript plugin, a shell-script config, a workflow script). It
    is classified and listed; reading what it does is code analysis (MartianSecurity/martian-notes#429)."""
    AGENT_CODE = "agent_code"
    """A Python or TypeScript source file that builds an agent, calls a model or implements an MCP
    server (``martian.scanner.agentcode``)."""
    AGENT_FRAMEWORK = "agent_framework"
    """An agent framework or MCP SDK the code uses, with its version and rule set."""
    AGENT = "agent"
    """An agent built in code, with its prompt, tools, MCP servers, delegates and approval settings."""
    AGENT_TOOL = "agent_tool"
    """A tool declared in code, with what it can do and whether it asks a person first."""
    AGENT_PROMPT = "agent_prompt"
    """Text the code puts into a model's system prompt or instructions."""
    AGENT_COMPONENT = "agent_component"
    """Another framework construct: an execution backend, a sandbox, a middleware, a runner, a team."""
    MCP_SERVER_CODE = "mcp_server_code"
    """An MCP server implemented in the scanned code, with its listening address and authentication."""


class Scope(StrEnum):
    """Where a file sits, which decides who controls it."""

    PROJECT = "project"
    """In the repository: anyone who can change the repository controls it."""
    PLUGIN = "plugin"
    """Shipped inside a plugin or extension."""
    USER = "user"
    MANAGED = "managed"
    """Enterprise or device policy."""
    REMOTE = "remote"
    """Returned by a server at run time, such as a remote MCP server's tool list."""
    PACKAGE = "package"
    """Inside an installed package (``node_modules``, ``site-packages``)."""


class Approval(StrEnum):
    """What a client asks before it loads or runs a file of this kind from this place."""

    NONE = "none"
    """Loaded or run with no prompt."""
    TRUST = "trust"
    """Loaded once the folder or workspace is trusted; no prompt per item after that."""
    PER_ITEM = "per_item"
    """Each item (a server, a hook) is approved on its own."""
    INSTALL = "install"
    """Loaded once a person installs or enables the plugin or extension that carries it."""
    UNKNOWN = "unknown"
    """The vendor's documentation does not say."""


class Headless(StrEnum):
    """What a client's non-interactive run (CI, ``-p``, an SDK) does with the approval above."""

    SKIPS_PROMPT = "skips_prompt"
    """The folder is treated as trusted and nothing is asked."""
    KEEPS_PROMPT = "keeps_prompt"
    """Anything that needs approval is refused or skipped."""
    NO_HEADLESS = "no_headless"
    """The client has no non-interactive mode."""
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ClientLoad:
    """One client that loads a file: by which path, from which scope, and what it asks first.

    ``pattern`` is the entry of the client path map that matched (``martian.scanner.parsers.clients``).
    ``legacy`` marks a path the client still reads after a rename or move. ``by_default`` is false
    when the client reads the file only after a setting is turned on. ``source`` cites the row of the
    format inventory the entry comes from.
    """

    client: str
    pattern: str
    scope: Scope
    approval: Approval
    headless: Headless
    legacy: bool = False
    by_default: bool = True
    source: str = ""

    @property
    def without_approval(self) -> bool:
        """Loaded with no prompt at all, or with none in a headless run."""
        return self.approval is Approval.NONE or (
            self.approval in {Approval.TRUST, Approval.PER_ITEM} and self.headless is Headless.SKIPS_PROMPT
        )


@dataclass(frozen=True)
class AgentFile:
    """One agent file and the parser family that reads it, with every client that loads it.

    ``plugin_root`` is the plugin folder a plugin component belongs to; ``package`` the installed
    package (``npm:<name>``, ``pypi:<name>``) a file inside a dependency belongs to.
    """

    path: str
    family: str
    adapter: str
    loads: tuple[ClientLoad, ...] = ()
    plugin_root: str | None = None
    package: str | None = None

    @property
    def scope(self) -> Scope:
        if self.package is not None:
            return Scope.PACKAGE
        if self.plugin_root is not None:
            return Scope.PLUGIN
        scopes = {load.scope for load in self.loads}
        return Scope.PLUGIN if scopes == {Scope.PLUGIN} else Scope.PROJECT

    def to_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "family": self.family,
            "adapter": self.adapter,
            "scope": self.scope.value,
            "plugin_root": self.plugin_root,
            "package": self.package,
            "clients": sorted({load.client for load in self.loads}),
            "legacy_for": sorted({load.client for load in self.loads if load.legacy}),
            "without_approval": sorted({load.client for load in self.loads if load.without_approval}),
        }


@dataclass(frozen=True)
class Fact:
    """One normalised inventory fact, such as a server's transport or an auto-approve flag.

    ``name`` is from a fixed vocabulary per component kind (docs/how-it-works.md lists it); ``value``
    is JSON-safe; ``span`` is where the file says it.
    """

    name: str
    value: Any
    span: Span


@dataclass(frozen=True)
class Span:
    """A range of the original bytes of one file.

    Offsets are byte offsets into the file, end exclusive. Lines and columns are 1-based; a column
    counts characters, not bytes, from the start of its line.
    """

    path: str
    start_offset: int
    end_offset: int
    start_line: int
    start_column: int
    end_line: int
    end_column: int


@dataclass(frozen=True)
class SourceFile:
    """A file a parser read, with its original bytes.

    The bytes stay in memory for the length of the scan so that a span can be turned back into the
    exact text it covers. They are not part of the JSON form.
    """

    path: str
    data: bytes = field(repr=False)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    def span(self, start_offset: int, end_offset: int) -> Span:
        """The span of ``data[start_offset:end_offset]``."""
        if not 0 <= start_offset <= end_offset <= len(self.data):
            raise ValueError(f"span {start_offset}:{end_offset} is outside {self.path} ({len(self.data)} bytes)")
        start_line, start_column = self._position(start_offset)
        end_line, end_column = self._position(end_offset)
        return Span(self.path, start_offset, end_offset, start_line, start_column, end_line, end_column)

    def whole(self) -> Span:
        return self.span(0, len(self.data))

    def excerpt(self, span: Span) -> bytes:
        """The original bytes a span covers."""
        if span.path != self.path:
            raise ValueError(f"span is in {span.path}, not {self.path}")
        return self.data[span.start_offset : span.end_offset]

    def _position(self, offset: int) -> tuple[int, int]:
        line = self.data.count(b"\n", 0, offset) + 1
        line_start = self.data.rfind(b"\n", 0, offset) + 1
        column = len(self.data[line_start:offset].decode("utf-8", errors="replace")) + 1
        return line, column

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "size": len(self.data), "sha256": self.sha256}


@dataclass(frozen=True)
class Text:
    """A piece of text the add-on declares, such as its description or its instruction body."""

    value: str
    span: Span


class CapabilityKind(StrEnum):
    """A declared setting that changes what the add-on may do when it is loaded."""

    PRE_APPROVED_TOOLS = "pre_approved_tools"
    DISALLOWED_TOOLS = "disallowed_tools"
    PERMISSIONS = "permissions"
    HOOKS = "hooks"
    MCP_SERVERS = "mcp_servers"
    SHELL = "shell"
    INSTALL_SPEC = "install_spec"


@dataclass(frozen=True)
class Capability:
    """A declared capability: the key that declares it, its value as written, and where.

    ``items`` lists the separate entries when the value is a list of names, such as the tools in
    ``allowed-tools``. ``value`` is the parsed value, made JSON-safe.
    """

    kind: CapabilityKind
    key: str
    value: Any
    items: tuple[str, ...]
    span: Span


@dataclass(frozen=True)
class Execution:
    """Text in the add-on that a client runs as a command, with the mechanism that runs it."""

    command: str
    mechanism: str
    span: Span


class PermissionKind(StrEnum):
    """What a permission, approval or sandbox setting controls (MartianSecurity/martian-notes#413)."""

    DEFAULT_MODE = "default_mode"
    """The approval mode a session starts in."""
    ALLOW = "allow"
    """A rule that runs a tool without asking."""
    ASK = "ask"
    DENY = "deny"
    AUTO_APPROVE = "auto_approve"
    """A per-server or per-tool flag that skips the prompt for an MCP tool."""
    SANDBOX = "sandbox"
    """Whether commands run in a sandbox, and how strict it is."""
    SANDBOX_FILESYSTEM = "sandbox_filesystem"
    """Paths a sandbox lets the agent read or write beyond the workspace."""
    SANDBOX_NETWORK = "sandbox_network"
    """What a sandbox lets commands reach on the network."""
    SERVER_APPROVAL = "server_approval"
    """Which MCP servers start without their own prompt."""
    HOOK_CONTROL = "hook_control"
    """Whether hooks are on, and whose hooks run."""
    PROMPT_SKIP = "prompt_skip"
    """A switch that removes a safety prompt, such as the bypass-mode warning."""


class ToolClass(StrEnum):
    SHELL = "shell"
    FILE_READ = "file_read"
    FILE_WRITE = "file_write"
    NETWORK = "network"
    MCP = "mcp"
    ANY = "any"
    """Every tool, such as a wildcard rule."""
    OTHER = "other"


class Effect(StrEnum):
    """Whether a setting lets the agent do more without asking, or less."""

    WIDENS = "widens"
    NARROWS = "narrows"
    NEUTRAL = "neutral"


@dataclass(frozen=True)
class PermissionSetting:
    """One permission, approval or sandbox setting, normalised across clients.

    - ``client``: the client whose format this is; ``key``: the key path as written
      (``permissions.defaultMode``, ``approval_policy``); ``value``: the value as written.
    - ``normalised``: the value in the shared vocabulary: a mode (``ask``, ``plan``, ``auto_edit``,
      ``auto``, ``bypass``, ``deny_unless_allowed``), a rule, a path or a host.
    - ``repo_controlled``: a file in the repository sets it, so whoever can change the repository can
      change what the agent may do. Whether the client honours it before the folder is trusted is in
      the artifact's ``loaded_by``.
    """

    client: str
    kind: PermissionKind
    key: str
    value: Any
    normalised: str | None
    tool_class: ToolClass | None
    effect: Effect
    repo_controlled: bool
    span: Span


class BundledRole(StrEnum):
    SCRIPT = "script"
    REFERENCE = "reference"
    ASSET = "asset"
    OTHER = "other"


@dataclass(frozen=True)
class BundledFile:
    """A file shipped with the add-on, by its path relative to the scanned root."""

    path: str
    role: BundledRole
    size: int
    sha256: str


class ReferenceKind(StrEnum):
    """What a reference points at."""

    URL = "url"
    GIT_REPOSITORY = "git_repository"
    PACKAGE = "package"
    DOMAIN = "domain"
    CONTAINER_IMAGE = "container_image"
    CLOUD_HOST = "cloud_host"
    LOCAL_PATH = "local_path"
    COMMAND = "command"
    ADD_ON = "add_on"
    RUNTIME = "runtime"
    """A language runtime an instruction or build file installs: Node.js, Python, Go and others."""


EXTERNAL_KINDS = frozenset(
    {
        ReferenceKind.URL,
        ReferenceKind.GIT_REPOSITORY,
        ReferenceKind.PACKAGE,
        ReferenceKind.DOMAIN,
        ReferenceKind.CONTAINER_IMAGE,
        ReferenceKind.CLOUD_HOST,
        ReferenceKind.ADD_ON,
        ReferenceKind.RUNTIME,
    }
)
"""Kinds that name something outside the scanned files. Only these are resolved and counted in the
coverage; a local path or a command is an inventory fact with nothing outside to ask."""


class ReferenceRole(StrEnum):
    """What the agent or an installer does with a reference. The role decides how much it matters."""

    INSTRUCTION_SOURCE = "instruction_source"
    """The agent is told to read it and follow it."""
    EXECUTED_CODE = "executed_code"
    """The agent, a client or an installer runs it."""
    DEPENDENCY = "dependency"
    """It is installed."""
    DATA = "data"
    """It is read as input."""
    LINK = "link"
    """It is cited and nothing acts on it."""


class PinState(StrEnum):
    """Whether a package or repository reference names one fixed version."""

    PINNED = "pinned"
    """An exact version, or a full commit id."""
    RANGE = "range"
    """A version range: what it installs changes as new versions are published."""
    UNPINNED = "unpinned"
    """No version, or a tag such as ``latest``: whatever is newest on the day."""


@dataclass(frozen=True)
class Reference:
    """Something the add-on points at outside itself, with its role and where it is written.

    - ``value``: the text as written, such as ``npx -y example-mcp`` or a URL.
    - ``target``: the normalised thing a resolver asks about: ``pypi:requests``,
      ``github.com/owner/repo``, a URL without its fragment, an expanded path.
    - ``via``: what the extractor read it from: ``markdown_link``, ``shell_command``,
      ``requirements_txt``, ``mcp_server``, ``package_lock``.
    - ``ecosystem``, ``name`` and ``version``: for a package, its registry (``pypi``, ``npm``), its
      name and the version or range as written; for a repository, its host, ``owner/repo`` and ref.
    - ``pin``: for a package or repository, whether the version is fixed.
    - ``direct``: false for a dependency that another dependency pulls in. ``pulled_in_by`` is then
      the chain from a direct dependency down to it, by ``ecosystem:name``.
    """

    kind: ReferenceKind
    role: ReferenceRole
    value: str
    target: str
    span: Span
    via: str
    ecosystem: str | None = None
    name: str | None = None
    version: str | None = None
    pin: PinState | None = None
    direct: bool = True
    pulled_in_by: tuple[str, ...] = ()
    lockfile_importers: tuple[str, ...] = ()
    """Scan-relative project directories whose pnpm manifest this package pins."""

    @property
    def id(self) -> str:
        """Stable across scans: the kind, role, target and file, not the line, so moving text keeps it."""
        hasher = hashlib.sha256()
        for part in (self.kind.value, self.role.value, self.target, self.span.path, *self.pulled_in_by):
            hasher.update(part.encode("utf-8", "surrogateescape"))  # a byte that is not UTF-8 is hashed as written
            hasher.update(b"\0")
        if self.via == "pnpm_lock" and self.version is not None:
            # Several importers can pin different versions directly in the same lockfile.
            hasher.update(self.version.encode("utf-8"))
        return f"ref-{hasher.hexdigest()[:24]}"

    @property
    def external(self) -> bool:
        return self.kind in EXTERNAL_KINDS


@dataclass(frozen=True)
class ParseProblem:
    """Something a parser could not read as the format expects, reported instead of raised.

    ``path`` is the file or folder concerned, relative to the scanned root. ``span`` is ``None``
    when the problem has no place inside a file, such as a symbolic link that was not followed.
    """

    code: str
    message: str
    path: str
    span: Span | None = None


@dataclass(frozen=True)
class Artifact:
    """One add-on component, in the shape every parser returns.

    - ``kind``: what the component is.
    - ``source``: the file that declares it, with its original bytes.
    - ``name`` and ``declared_purpose``: what it calls itself and what it says it is for.
    - ``instructions``: the text a model reads when the component is used.
    - ``capabilities``: declared settings that change what it may do.
    - ``executions``: text a client runs as a command.
    - ``bundled_files``: files shipped with it.
    - ``references``: what it and its bundled files point at, each with a role and a span
      (``martian.scanner.references``, filled by the references stage).
    - ``loaded_by``: every client that loads it, with the scope, the approval it asks for and
      whether the path is a legacy one (MartianSecurity/martian-notes#416).
    - ``declared``: every declared field as parsed, so a client extra the parser does not model is
      kept, not dropped.
    - ``problems``: what could not be parsed. A problem is reported, never treated as clean.
    - ``key``: where in its file the component is declared, as a path of keys
      (``/mcpServers/notes``, ``/hooks/PreToolUse/0/hooks/1``); ``None`` when the whole file is the
      component. ``span`` covers that declaration.
    - ``scope``: where the file sits (project, plugin, user, managed, remote, package).
    - ``parent``: the :attr:`id` of the component this one belongs to: a plugin's skills and
      servers, a settings file's hooks, a remote server's tools.
    - ``facts``: normalised inventory facts, each with a span.
    - ``permissions``: normalised permission, approval and sandbox settings.
    """

    kind: ComponentKind
    source: SourceFile
    name: str | None = None
    declared_purpose: Text | None = None
    instructions: Text | None = None
    capabilities: tuple[Capability, ...] = ()
    executions: tuple[Execution, ...] = ()
    bundled_files: tuple[BundledFile, ...] = ()
    references: tuple[Reference, ...] = ()
    loaded_by: tuple[ClientLoad, ...] = ()
    declared: dict[str, Any] = field(default_factory=dict)
    problems: tuple[ParseProblem, ...] = ()
    key: str | None = None
    span: Span | None = None
    scope: Scope = Scope.PROJECT
    parent: str | None = None
    facts: tuple[Fact, ...] = ()
    permissions: tuple[PermissionSetting, ...] = ()
    model_version: int = ARTIFACT_MODEL_VERSION

    @property
    def id(self) -> str:
        """Stable across scans: the kind, the file and the key, not the line, so moving text keeps it."""
        hasher = hashlib.sha256()
        for part in (self.kind.value, self.source.path, self.key or ""):
            hasher.update(part.encode("utf-8"))
            hasher.update(b"\0")
        return f"art-{hasher.hexdigest()[:24]}"

    def fact(self, name: str) -> Fact | None:
        """The first fact with this name."""
        return next((item for item in self.facts if item.name == name), None)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["id"] = self.id
        data["source"] = self.source.to_json()
        for item, reference in zip(data["references"], self.references, strict=True):
            item["id"] = reference.id
            item.pop("lockfile_importers")
        for item, load in zip(data["loaded_by"], self.loaded_by, strict=True):
            item["without_approval"] = load.without_approval
        return data
