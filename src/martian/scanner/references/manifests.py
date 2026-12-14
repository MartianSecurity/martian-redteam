"""Dependencies declared in manifests and lockfiles, with direct and transitive told apart.

- ``requirements*.txt``: one requirement per line. A ``pip-compile`` file's ``# via`` comments give
  the chain that pulls a pinned package in.
- ``pyproject.toml``: ``[project]`` dependencies and optional dependencies, dependency groups,
  build requirements and Poetry dependencies.
- ``package.json``: the four dependency maps, and the commands in ``scripts``; the install
  lifecycle scripts run on install and are recorded as commands.
- ``package-lock.json`` and ``npm-shrinkwrap.json`` (versions 1 to 3), ``pnpm-lock.yaml`` (version 9),
  ``uv.lock`` and ``poetry.lock``: locked packages and the shortest chain from a direct dependency.
- ``Dockerfile``: base images and ``RUN`` commands. Compose files: ``image:`` lines.

Each function returns references with the line their value is written on.
"""

from __future__ import annotations

import json
import posixpath
import re
import tomllib
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from martian.scanner.artifacts import PinState, ReferenceRole, SourceFile
from martian.scanner.references.commands import command_references, image_reference
from martian.scanner.references.found import Found, package, repository
from martian.scanner.references.located import Line, Located
from martian.scanner.references.specs import (
    NPM,
    PYPI,
    PackageSpec,
    RepositorySpec,
    npm_dependency,
    npm_pin,
    parse_npm_spec,
    parse_pypi_requirement,
    pypi_normalise,
    valid_npm_name,
    valid_pypi_name,
)
from martian.scanner.references.structured import launch_command
from martian.scanner.references.text import Placed, local_path, shell_lines
from martian.scanner.references.urls import URL_PATTERN, url_reference

if TYPE_CHECKING:
    from martian.scanner.parsers.tree import Node

NPM_LOCKFILES = frozenset({"package-lock.json", "npm-shrinkwrap.json"})
PNPM_LOCKFILE = "pnpm-lock.yaml"
NODE_LOCKFILES = NPM_LOCKFILES | {PNPM_LOCKFILE}

LIFECYCLE_SCRIPTS = frozenset(
    {"preinstall", "install", "postinstall", "prepare", "prepublish", "preprepare", "postprepare"}
)
_REQUIREMENT_OPTION = re.compile(
    r"^\s*(-r|--requirement|-c|--constraint|-e|--editable|-i|--index-url|--extra-index-url|-f|--find-links)[\s=]+(\S+)"
)
_VIA = re.compile(r"^\s*#\s+via(?:\s+(.*))?$")
_VIA_ITEM = re.compile(r"^\s*#\s{2,}(\S.*)$")


class ManifestError(ValueError):
    """A manifest that does not parse. The caller records it as a parse problem."""


def requirements_txt(located: Located) -> list[Placed]:
    placed: list[Placed] = []
    entries: list[tuple[Placed, list[str]]] = []
    current: tuple[Placed, list[str]] | None = None
    in_via = False
    for line in located:
        text = line.text
        via = _VIA.match(text)
        if via is not None and current is not None:
            in_via = True
            if via.group(1):
                current[1].append(via.group(1).strip())
            continue
        item = _VIA_ITEM.match(text)
        if in_via and item is not None and current is not None:
            current[1].append(item.group(1).strip())
            continue
        in_via = False
        option = _REQUIREMENT_OPTION.match(text)
        if option is not None:
            flag, value = option.groups()
            start = option.start(2)
            if URL_PATTERN.match(value):
                role = ReferenceRole.DEPENDENCY
                placed.append(Placed(url_reference(value, role, "requirements_txt", start, start + len(value)), line))
            elif flag in {"-r", "--requirement", "-c", "--constraint"}:
                placed.append(
                    Placed(
                        local_path(value, ReferenceRole.DEPENDENCY, "requirements_txt", start, start + len(value)), line
                    )
                )
            current = None
            continue
        body = text.split(" #", 1)[0].split("\t#", 1)[0]
        if not body.strip() or body.lstrip().startswith("#"):
            continue
        lead = len(body) - len(body.lstrip())
        requirement = body.strip()
        spec = parse_pypi_requirement(requirement)
        if spec is None:
            for match in URL_PATTERN.finditer(body):
                found = url_reference(
                    match.group(0), ReferenceRole.DEPENDENCY, "requirements_txt", match.start(), match.end()
                )
                placed.append(Placed(found, line))
            current = None
            continue
        entry = Placed(
            package(spec, ReferenceRole.DEPENDENCY, requirement, "requirements_txt", lead, lead + len(requirement)),
            line,
        )
        current = (entry, [])
        entries.append(current)
    parents: dict[str, str] = {}
    direct: set[str] = set()
    for entry, vias in entries:
        name = entry.found.name or ""
        package_parents = [
            pypi_normalise(item) for item in vias if valid_pypi_name(item.split()[0]) and not item.startswith("-")
        ]
        if not vias or len(package_parents) < len(vias):
            direct.add(name)
        elif package_parents:
            parents[name] = package_parents[0]
    for entry, _vias in entries:
        name = entry.found.name or ""
        if name in direct or name not in parents:
            placed.append(entry)
            continue
        chain = _chain_up(name, parents, direct)
        placed.append(
            replace(
                entry, found=replace(entry.found, direct=False, pulled_in_by=tuple(f"{PYPI}:{item}" for item in chain))
            )
        )
    return placed


def _chain_up(name: str, parents: Mapping[str, str], direct: set[str]) -> list[str]:
    chain: list[str] = []
    seen = {name}
    current = parents.get(name)
    while current is not None and current not in seen:
        chain.append(current)
        seen.add(current)
        if current in direct:
            break
        current = parents.get(current)
    return list(reversed(chain))


def pyproject_toml(located: Located) -> list[Placed]:
    data = _toml(located)
    requirements: list[str] = []
    project = data.get("project")
    if isinstance(project, Mapping):
        requirements.extend(_strings(project.get("dependencies")))
        optional = project.get("optional-dependencies")
        if isinstance(optional, Mapping):
            for group in optional.values():
                requirements.extend(_strings(group))
    groups = data.get("dependency-groups")
    if isinstance(groups, Mapping):
        for group in groups.values():
            requirements.extend(_strings(group))
    build = data.get("build-system")
    if isinstance(build, Mapping):
        requirements.extend(_strings(build.get("requires")))
    placed: list[Placed] = []
    for requirement in requirements:
        spec = parse_pypi_requirement(requirement)
        if spec is not None:
            placed.extend(
                _at(located, package(spec, ReferenceRole.DEPENDENCY, requirement, "pyproject_toml", 0, 0), requirement)
            )
        else:
            for match in URL_PATTERN.finditer(requirement):
                found = url_reference(match.group(0), ReferenceRole.DEPENDENCY, "pyproject_toml", 0, 0)
                placed.extend(_at(located, found, match.group(0)))
    poetry = data.get("tool", {}).get("poetry", {}) if isinstance(data.get("tool"), Mapping) else {}
    poetry_deps = poetry.get("dependencies") if isinstance(poetry, Mapping) else None
    if isinstance(poetry_deps, Mapping):
        for name, constraint in poetry_deps.items():
            if name == "python" or not valid_pypi_name(str(name)):
                continue
            version = constraint.get("version") if isinstance(constraint, Mapping) else constraint
            spec = _poetry_spec(str(name), version if isinstance(version, str) else None)
            placed.extend(
                _at(located, package(spec, ReferenceRole.DEPENDENCY, str(name), "pyproject_toml", 0, 0), f"{name}")
            )
    return placed


def _poetry_spec(name: str, version: str | None) -> PackageSpec:
    if version is None or version.strip() in {"", "*"}:
        return PackageSpec(PYPI, pypi_normalise(name), None, PinState.UNPINNED)
    stripped = version.strip()
    if re.match(r"^=?=?\s*\d[\w.!+-]*$", stripped) and not re.search(r"[*^~<>]", stripped):
        return PackageSpec(PYPI, pypi_normalise(name), stripped.lstrip("= "), PinState.PINNED)
    return PackageSpec(PYPI, pypi_normalise(name), stripped, PinState.RANGE)


def poetry_direct_names(located: Located) -> set[str]:
    """The names a ``pyproject.toml`` declares, normalised, for telling direct from transitive in a lock."""
    names: set[str] = set()
    for item in pyproject_toml(located):
        if item.found.name is not None and item.found.ecosystem == PYPI:
            names.add(item.found.name)
    return names


def package_json(located: Located) -> list[Placed]:
    data = _json(located)
    placed: list[Placed] = []
    for field in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
        deps = data.get(field)
        if not isinstance(deps, Mapping):
            continue
        for name, spec_text in deps.items():
            if not isinstance(spec_text, str):
                continue
            spec = npm_dependency(str(name), spec_text)
            if isinstance(spec, PackageSpec):
                found = package(spec, ReferenceRole.DEPENDENCY, f"{name}@{spec_text}", "package_json", 0, 0)
                placed.extend(_at(located, found, f'"{name}"'))
            elif isinstance(spec, RepositorySpec):
                found = repository(spec, ReferenceRole.DEPENDENCY, spec_text, "package_json", 0, 0)
                placed.extend(_at(located, found, spec_text))
            elif URL_PATTERN.match(spec_text.removeprefix("git+")):
                found = url_reference(spec_text, ReferenceRole.DEPENDENCY, "package_json", 0, 0)
                placed.extend(_at(located, found, spec_text))
    scripts = data.get("scripts")
    if isinstance(scripts, Mapping):
        for name, command in scripts.items():
            if not isinstance(command, str) or not command.strip():
                continue
            items = (
                launch_command(command, via="package_script")
                if name in LIFECYCLE_SCRIPTS
                else command_references(command, via="package_script")
            )
            anchor = json.dumps(command)[1:-1]
            position = _line_of(located, anchor)
            if position is None:
                continue
            line, at = position
            for item in items:
                if anchor == command:
                    placed.append(Placed(item.shifted(at), line))
                else:
                    placed.append(Placed(replace(item, start=at, end=at + len(anchor)), line))
    return placed


def selected_node_lock(path: str, files: Mapping[str, bytes]) -> bool:
    """The lockfile used by the manager declared by its sibling manifest."""
    folder, name = posixpath.split(path)
    name = name.lower()
    manifest_path = posixpath.join(folder, "package.json")
    content = files.get(manifest_path)
    manager = None
    if content is not None:
        # The manifest's own read reports any parse error.
        with suppress(ManifestError):
            manager = _json(Located(SourceFile(manifest_path, content))).get("packageManager")
    kind = manager.partition("@")[0] if isinstance(manager, str) else None
    if kind == "pnpm":
        return name == PNPM_LOCKFILE
    if kind == "npm" and name not in NPM_LOCKFILES:
        return False
    return name != "package-lock.json" or posixpath.join(folder, "npm-shrinkwrap.json") not in files


def package_lock(located: Located, direct_names: set[str] | None = None) -> list[Placed]:
    packages = npm_lock_entries(located)
    root = packages.get("", {}) if isinstance(packages.get(""), Mapping) else {}
    direct = set(direct_names or ())
    for field in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
        deps = root.get(field)
        if isinstance(deps, Mapping):
            direct.update(str(name) for name in deps)
    if not direct:
        required = {str(name) for entry in packages.values() if isinstance(entry, Mapping) for name in _deps(entry)}
        direct = {_name_at(location) for location in packages if location.count("node_modules/") == 1} - required

    def resolve(location: str, name: str) -> str | None:
        base = location
        while True:
            candidate = f"{base}/node_modules/{name}" if base else f"node_modules/{name}"
            if candidate in packages:
                return candidate
            if not base:
                return None
            cut = base.rfind("/node_modules/")
            base = base[:cut] if cut >= 0 else ""

    chains: dict[str, tuple[str, ...]] = {}
    queue: deque[tuple[str, tuple[str, ...]]] = deque()
    for name in sorted(direct):
        location = resolve("", name)
        if location is not None and location not in chains:
            chains[location] = ()
            queue.append((location, ()))
    while queue:
        location, chain = queue.popleft()
        entry = packages.get(location)
        if not isinstance(entry, Mapping):
            continue
        here = (*chain, f"{NPM}:{_name_at(location, entry)}")
        for name in sorted(_deps(entry)):
            child = resolve(location, name)
            if child is not None and child not in chains:
                chains[child] = here
                queue.append((child, here))

    placed: list[Placed] = []
    for location, entry in packages.items():
        if not location or not isinstance(entry, Mapping) or entry.get("link") or "node_modules/" not in location:
            continue
        name = _name_at(location, entry)
        version = entry.get("version")
        if not valid_npm_name(name) or not isinstance(version, str):
            continue
        chain = chains.get(location, ())
        is_direct = location in chains and not chain
        spec = PackageSpec(NPM, name.lower(), version, PinState.PINNED)
        found = replace(
            package(spec, ReferenceRole.DEPENDENCY, f"{name}@{version}", "package_lock", 0, 0),
            direct=is_direct,
            pulled_in_by=chain,
        )
        placed.extend(_at(located, found, f'"{location}"', f'"{name}"'))
    return placed


def npm_lock_entries(located: Located) -> Mapping[str, Any]:
    """Package locations and their lock metadata across npm's three lockfile versions."""
    data = _json(located)
    packages = data.get("packages")
    if isinstance(packages, Mapping):
        return packages
    try:
        return _v1_packages(data.get("dependencies"))
    except RecursionError:
        raise ManifestError("npm lockfile dependency tree is too deeply nested") from None


def _v1_packages(dependencies: Any, prefix: str = "") -> dict[str, Any]:
    packages: dict[str, Any] = {}
    if not isinstance(dependencies, Mapping):
        return packages
    for name, entry in dependencies.items():
        if not isinstance(entry, Mapping):
            continue
        location = f"{prefix}node_modules/{name}"
        packages[location] = {
            "version": entry.get("version"),
            "dependencies": entry.get("requires", {}),
            "resolved": entry.get("resolved"),
            "integrity": entry.get("integrity"),
            "inBundle": entry.get("bundled"),
        }
        packages.update(_v1_packages(entry.get("dependencies"), location + "/"))
    return packages


def _name_at(location: str, entry: Mapping[str, Any] | None = None) -> str:
    if entry is not None and isinstance(entry.get("name"), str):
        return str(entry["name"])
    return location.rsplit("node_modules/", 1)[-1]


def _deps(entry: Mapping[str, Any]) -> Iterable[str]:
    for field in ("dependencies", "optionalDependencies", "peerDependencies"):
        deps = entry.get(field)
        if isinstance(deps, Mapping):
            yield from (str(name) for name in deps)


def pnpm_lock(located: Located) -> list[Placed]:
    """Read pnpm v9 packages and the paths that reach them through importer snapshots."""
    # The configuration packages also use these manifest readers.
    from martian.scanner.parsers.tree import load_yaml

    loaded = load_yaml(located.source.data)
    root = loaded.root
    if root is None or not root.is_map or loaded.problems:
        raise ManifestError("pnpm lockfile does not load as an unambiguous YAML mapping")
    version = root.get("lockfileVersion")
    if version is None or str(version.value) != "9.0":
        raise ManifestError("only pnpm lockfile version 9.0 is supported")
    importers, packages, snapshots = root.get("importers"), root.get("packages"), root.get("snapshots")
    if packages is None and snapshots is None and importers is not None and importers.is_map:
        return []  # a workspace without any external packages
    if (
        importers is None
        or not importers.is_map
        or packages is None
        or not packages.is_map
        or snapshots is None
        or not snapshots.is_map
    ):
        raise ManifestError("pnpm lockfile requires importer, package and snapshot mappings")

    roots: set[str] = set()
    project_folders: dict[str, set[str]] = {}
    folder = posixpath.dirname(located.source.path)
    for path, importer in importers.items():
        relative = posixpath.normpath(path)
        if posixpath.isabs(relative) or relative == ".." or relative.startswith("../") or "\\" in path:
            continue
        project = posixpath.join(folder, relative) if relative != "." else folder
        for name, entry in _pnpm_dependencies(importer, ("dependencies", "devDependencies", "optionalDependencies")):
            resolved = entry.get("version")
            if resolved is not None and (key := _pnpm_key(name, resolved.text())) is not None:
                roots.add(key)
                project_folders.setdefault(key.split("(", 1)[0], set()).add(project)

    pending: deque[tuple[str, tuple[str, ...]]] = deque((key, ()) for key in sorted(roots))
    seen: set[str] = set()
    chains: dict[str, tuple[str, ...]] = {}
    while pending:
        key, chain = pending.popleft()
        if key in seen:
            continue
        seen.add(key)
        base = key.split("(", 1)[0]
        spec = parse_npm_spec(base)
        if spec is None or spec.pin is not PinState.PINNED:
            continue
        chains.setdefault(base, chain)
        snapshot = snapshots.get(key)
        if snapshot is not None:
            for name, dependency in _pnpm_dependencies(snapshot, ("dependencies", "optionalDependencies")):
                child = _pnpm_key(name, dependency.text())
                if child is not None:
                    pending.append((child, (*chain, spec.target)))

    placed: list[Placed] = []
    for key, entry in packages.items():
        spec = parse_npm_spec(key)
        if not entry.is_map or spec is None or spec.pin is not PinState.PINNED:
            continue
        line, start = located.position(entry.span(located.source).start_offset)
        package_chain = chains.get(key)
        found = package(spec, ReferenceRole.DEPENDENCY, key, "pnpm_lock", start, len(line.text))
        placed.append(
            Placed(
                replace(
                    found,
                    direct=package_chain == (),
                    pulled_in_by=package_chain or (),
                    lockfile_importers=tuple(sorted(project_folders.get(key, ()))),
                ),
                line,
            )
        )
    return placed


def _pnpm_dependencies(node: Node, fields: tuple[str, ...]) -> Iterator[tuple[str, Node]]:
    for field in fields:
        mapped = node.get(field)
        if mapped is not None:
            yield from mapped.items()


def _pnpm_key(name: str, value: str | None) -> str | None:
    if value is None:
        return None
    if npm_pin(value.split("(", 1)[0]) is PinState.PINNED:
        return f"{name}@{value}"
    alias = value.removeprefix("npm:")
    spec = parse_npm_spec(alias.split("(", 1)[0])
    return alias if spec is not None and spec.pin is PinState.PINNED else None


def toml_lock(located: Located, *, via: str, direct_names: set[str] | None = None) -> list[Placed]:
    """``uv.lock`` or ``poetry.lock``: ``[[package]]`` tables with a name, a version and dependencies."""
    data = _toml(located)
    entries = [
        item for item in data.get("package", []) if isinstance(item, Mapping) and isinstance(item.get("name"), str)
    ]
    by_name: dict[str, Mapping[str, Any]] = {}
    edges: dict[str, list[str]] = {}
    roots: set[str] = set()
    for entry in entries:
        name = pypi_normalise(str(entry["name"]))
        by_name.setdefault(name, entry)
        children: list[str] = []
        deps = entry.get("dependencies")
        if isinstance(deps, list):
            children.extend(
                pypi_normalise(str(dep["name"])) for dep in deps if isinstance(dep, Mapping) and "name" in dep
            )
        elif isinstance(deps, Mapping):
            children.extend(pypi_normalise(str(dep)) for dep in deps)
        for group_field in ("optional-dependencies", "dev-dependencies"):
            groups = entry.get(group_field)
            if isinstance(groups, Mapping):
                for group in groups.values():
                    if isinstance(group, list):
                        children.extend(
                            pypi_normalise(str(dep["name"]))
                            for dep in group
                            if isinstance(dep, Mapping) and "name" in dep
                        )
        edges[name] = children
        source = entry.get("source")
        if isinstance(source, Mapping) and ("editable" in source or "virtual" in source):
            roots.add(name)
    direct: set[str] = set(direct_names or ())
    for root in roots:
        direct.update(edges.get(root, []))
    if not direct:
        depended = {child for children in edges.values() for child in children}
        direct = set(by_name) - depended - roots
    chains: dict[str, tuple[str, ...]] = {}
    queue: deque[tuple[str, tuple[str, ...]]] = deque()
    for name in sorted(direct):
        if name in by_name and name not in chains:
            chains[name] = ()
            queue.append((name, ()))
    while queue:
        name, chain = queue.popleft()
        here = (*chain, f"{PYPI}:{name}")
        for child in edges.get(name, []):
            if child in by_name and child not in chains and child not in roots:
                chains[child] = here
                queue.append((child, here))
    placed: list[Placed] = []
    for name, entry in by_name.items():
        version = entry.get("version")
        if name in roots or not isinstance(version, str) or not valid_pypi_name(name):
            continue
        chain = chains.get(name, ())
        spec = PackageSpec(PYPI, name, version, PinState.PINNED)
        found = replace(
            package(spec, ReferenceRole.DEPENDENCY, f"{entry['name']}=={version}", via, 0, 0),
            direct=name in chains and not chain,
            pulled_in_by=chain,
        )
        placed.extend(_at(located, found, f'name = "{entry["name"]}"', line_start=True))
    return placed


def dockerfile(located: Located) -> list[Placed]:
    placed: list[Placed] = []
    run_lines: list[Line] = []
    stages: set[str] = set()
    for line in located:
        text = line.text
        base = re.match(r"^\s*FROM\s+(?:--platform=\S+\s+)?(\S+)(?:\s+AS\s+(\S+))?", text, re.IGNORECASE)
        if base is not None:
            image = base.group(1)
            if image.lower() != "scratch" and "$" not in image and image.lower() not in stages:
                item = image_reference(image, ReferenceRole.DEPENDENCY, "dockerfile", base.start(1), base.end(1))
                if item is not None:
                    placed.append(Placed(item, line))
            if base.group(2):
                stages.add(base.group(2).lower())  # a later FROM of this name is the stage, not an image
            continue
        run = re.match(r"^\s*RUN\s+", text, re.IGNORECASE)
        if run is not None or (run_lines and run_lines[-1].text.rstrip().endswith("\\")):
            if run is not None:
                run_lines = []
            run_lines.append(line)
            if not text.rstrip().endswith("\\"):
                placed.extend(_run(run_lines))
                run_lines = []
    if run_lines:
        placed.extend(_run(run_lines))
    return placed


def _run(lines: list[Line]) -> list[Placed]:
    first = lines[0]
    prefix = re.match(r"^\s*RUN\s+", first.text, re.IGNORECASE)
    cut = prefix.end() if prefix is not None else 0
    trimmed = [Line(first.number, first.start, " " * cut + first.text[cut:]), *lines[1:]]
    return shell_lines(trimmed, via="dockerfile")


def compose_images(located: Located) -> list[Placed]:
    placed: list[Placed] = []
    for line in located:
        match = re.match(r"^\s*image:\s*[\"']?([^\s\"'#]+)", line.text)
        if match is not None and "$" not in match.group(1):
            item = image_reference(match.group(1), ReferenceRole.DEPENDENCY, "compose", match.start(1), match.end(1))
            if item is not None:
                placed.append(Placed(item, line))
    return placed


def _at(located: Located, found: Found, *anchors: str, line_start: bool = False) -> list[Placed]:
    """Place a reference from parsed data on the first line that holds an anchor, else on line 1.

    With ``line_start`` the anchor must begin its line, as a TOML key does.
    """
    for anchor in anchors:
        position = _line_of(located, anchor, line_start=line_start)
        if position is not None:
            line, at = position
            return [Placed(replace(found, start=at, end=at + len(anchor)), line)]
    line = located.lines[0]
    return [Placed(replace(found, start=0, end=len(line.text)), line)]


def _line_of(located: Located, anchor: str, *, line_start: bool = False) -> tuple[Line, int] | None:
    for line in located:
        if line_start:
            if line.text.startswith(anchor):
                return line, 0
            continue
        at = line.text.find(anchor)
        if at >= 0:
            return line, at
    return None


def _strings(value: Any) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _json(located: Located) -> Mapping[str, Any]:
    try:
        data = json.loads(located.source.data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise ManifestError(f"{located.source.path} is not valid JSON: {type(error).__name__}") from None
    if not isinstance(data, Mapping):
        raise ManifestError(f"{located.source.path} is not a JSON object")
    return data


def _toml(located: Located) -> Mapping[str, Any]:
    try:
        return tomllib.loads(located.source.data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError, RecursionError) as error:  # ValueError: TOMLDecodeError, or a huge integer
        raise ManifestError(f"{located.source.path} is not valid TOML: {type(error).__name__}") from None
