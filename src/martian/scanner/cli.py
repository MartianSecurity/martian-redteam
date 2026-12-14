"""Inspect MCP configurations, skills, plugins and agent code. Local scans are offline by default."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import tomllib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from martian.scanner import __version__, gate
from martian.scanner.advisories import AdvisoryDatabase, AdvisoryDatabaseError, build
from martian.scanner.artifacts import SourceFile
from martian.scanner.assess.openai import OpenAIAnalyst
from martian.scanner.bom import to_cyclonedx
from martian.scanner.bundle import BundleError, scan_bundle
from martian.scanner.fetch.http import Fetcher, FetchSettings
from martian.scanner.findings.coverage import AnalysisState
from martian.scanner.findings.model import Severity
from martian.scanner.model import ScanResult
from martian.scanner.parsers.tool_list import parse_tool_list
from martian.scanner.pipeline import read_inventory, run_inventory, run_scan
from martian.scanner.references import extract_references
from martian.scanner.resolvers import ResolverSettings, Session
from martian.scanner.resolvers.allowed import AllowedSources, AllowedSourcesError
from martian.scanner.resolvers.credibility import CredibilityPolicy, PolicyError
from martian.scanner.resolvers.egress import EgressError, egress_transport, parse_patterns
from martian.scanner.resolvers.session import BudgetExhausted
from martian.scanner.rules import default_rule_set
from martian.scanner.rules.model import Maturity
from martian.scanner.rules.register import NOTICES_DIR
from martian.scanner.sources import SOURCE_TYPES, SourceError, fetch_source

GITHUB_TOKEN_ENV = "MARTIAN_SCANNER_GITHUB_TOKEN"
NETWORK_PATH_ENV = "MARTIAN_SCANNER_NETWORK_PATH"


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _main(argv)
    except (OSError, ValueError, SourceError, BudgetExhausted, AdvisoryDatabaseError) as error:
        print(f"martian scanner: {error}", file=sys.stderr)
        return 2


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="martian scanner", description=__doc__)
    parser.add_argument("--version", action="version", version=f"martian scanner {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    inventory = commands.add_parser("inventory", help="inventory a folder and print the result as JSON")
    inventory.add_argument("path", type=Path)
    bundle = commands.add_parser("bundle", help="unpack a zip or tar archive safely, inventory it and print JSON")
    bundle.add_argument("archive", type=Path)
    bundle.add_argument(
        "--scratch",
        type=Path,
        help="an empty folder to unpack into, kept afterwards; by default a temporary folder that is removed",
    )
    scan = commands.add_parser(
        "scan", help="extract references from a folder, optionally resolve them, print the report"
    )
    scan.add_argument("path", help="file, folder, or registry identifier with --registry")
    scan.add_argument("--registry", choices=SOURCE_TYPES, help="fetch a named source (network)")
    scan.add_argument("--version", dest="source_version", help="registry version or Git ref")
    scan.add_argument("--subpath", help="skill directory relative to a GitHub repository")
    scan.add_argument("--model", help="send redacted passages to the configured OpenAI-compatible model")
    scan.add_argument("--output", "-o", type=Path, help="write the report to this file")
    scan.add_argument("--format", choices=["text", "json", "html"], default="json")
    scan.add_argument(
        "--fail-on",
        choices=[s.value for s in Severity],
        help="exit 1 at this severity or higher, 2 for incomplete file coverage",
    )
    scan.add_argument("--require-references", action="store_true", help="exit 2 if reference coverage has gaps")
    scan.add_argument(
        "--resolve",
        action="store_true",
        help=(
            "ask GitHub, PyPI, npm, OSV, RDAP registries, DNS over HTTPS, container registries, the MCP Registry, "
            "remote MCP servers and referenced addresses about each reference (network); offline by default"
        ),
    )
    scan.add_argument("--max-requests", type=int, default=ResolverSettings().max_requests)
    scan.add_argument(
        "--fetch-depth",
        type=int,
        default=0,
        metavar="N",
        help=(
            "with --resolve, fetch what the add-on tells the agent to follow or run, and follow it N hops "
            "(0, the default, fetches nothing); model analysis requires --model"
        ),
    )
    scan.add_argument(
        "--client-version",
        action="append",
        default=[],
        metavar="CLIENT=VERSION",
        help="a client version that loads the add-on, such as claude-code=2.1.150 (repeatable)",
    )
    scan.add_argument(
        "--credibility-policy",
        type=Path,
        metavar="FILE",
        help="a TOML file of credibility thresholds and signal weights replacing the defaults",
    )
    scan.add_argument(
        "--allowed-sources",
        type=Path,
        metavar="FILE",
        help="a TOML file of the organisation's allowed domains and registry namespaces",
    )
    scan.add_argument(
        "--min-maturity",
        choices=[item.value for item in Maturity],
        default=Maturity.WARN.value,
        help="run rules at or above this maturity (default: warn)",
    )
    scan.add_argument(
        "--agent-in-ci",
        action="store_true",
        help="the repository is used by a coding agent in CI, headless, with no trust prompt: rate hooks and "
        "project settings higher",
    )
    scan.add_argument(
        "--list-servers",
        action="store_true",
        help="ask each remote MCP server the configuration names for its tools, prompts and resources (network)",
    )
    scan.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="HOST",
        help="with --resolve, ask only this host, or every host under .SUFFIX (repeatable); the rest are not attempted",
    )
    scan.add_argument(
        "--proxy",
        default="",
        metavar="http://HOST:PORT",
        help="with --resolve and --allow-host, ask through this proxy",
    )
    scan.add_argument(
        "--advisory-db",
        type=Path,
        metavar="FILE",
        help="check package advisories against this imported database instead of OSV; works without --resolve",
    )
    advisory = commands.add_parser("advisory-db", help="build an imported advisory database from OSV exports")
    advisory_commands = advisory.add_subparsers(dest="advisory_command", required=True)
    advisory_build = advisory_commands.add_parser(
        "build", help="read OSV export zips or folders of OSV records into a new database file"
    )
    advisory_build.add_argument("sources", type=Path, nargs="+")
    advisory_build.add_argument("--out", type=Path, required=True)
    bom = commands.add_parser("bom", help="inventory a folder and print it as a CycloneDX 1.6 AI bill of materials")
    bom.add_argument("path", type=Path)
    tools = commands.add_parser(
        "tools", help="read a captured MCP tool list (the backend's, or a listing's) and print its artifacts as JSON"
    )
    tools.add_argument("capture", type=Path)
    tools.add_argument("--name", help="the server's name, when the capture does not carry one")
    capabilities = commands.add_parser(
        "capabilities", help="print what the agents built in a folder's code can do, and the agent graph, as JSON"
    )
    capabilities.add_argument("path", type=Path)
    diff = commands.add_parser(
        "capability-diff", help="compare two folders (a base and a head) and print what the change lets agents do"
    )
    diff.add_argument("base", type=Path)
    diff.add_argument("head", type=Path)
    rules = commands.add_parser("rules", help="list the rule packs and their licence register entries as JSON")
    rules.add_argument("--notices", action="store_true", help="print the notices of imported rule packs instead")
    args = parser.parse_args(argv)
    if args.command == "scan":
        versions = dict(item.split("=", 1) for item in args.client_version if "=" in item)
        if len(versions) != len(args.client_version):
            print("martian scanner: --client-version takes CLIENT=VERSION", file=sys.stderr)
            return 2
        policy = None
        if args.credibility_policy is not None:
            try:
                policy = CredibilityPolicy.from_mapping(tomllib.loads(args.credibility_policy.read_text("utf-8")))
            except (OSError, tomllib.TOMLDecodeError, PolicyError) as error:
                print(f"martian scanner: cannot use the credibility policy: {error}", file=sys.stderr)
                return 2
        try:
            allow = parse_patterns(" ".join(args.allow_host))
        except EgressError as error:
            print(f"martian scanner: --allow-host: {error}", file=sys.stderr)
            return 2
        if (allow or args.proxy) and not (args.resolve or args.registry or args.list_servers):
            print("martian scanner: --allow-host and --proxy require a network operation", file=sys.stderr)
            return 2
        if args.advisory_db is not None:
            try:
                AdvisoryDatabase(args.advisory_db).close()
            except AdvisoryDatabaseError as error:
                print(f"martian scanner: {error}", file=sys.stderr)
                return 2
        allowed = AllowedSources()
        if args.allowed_sources is not None:
            try:
                allowed = AllowedSources.from_mapping(tomllib.loads(args.allowed_sources.read_text("utf-8")))
            except (OSError, tomllib.TOMLDecodeError, AllowedSourcesError) as error:
                print(f"martian scanner: cannot use the allowed sources: {error}", file=sys.stderr)
                return 2
        return _scan(args, allow, versions, policy, allowed)
    if args.command == "advisory-db":
        try:
            summary = build(args.sources, args.out)
        except (AdvisoryDatabaseError, OSError) as error:
            print(f"martian scanner: cannot build the advisory database: {error}", file=sys.stderr)
            return 2
        json.dump(summary.to_json(), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "bom":
        return _bom(args.path)
    if args.command == "tools":
        return _tools(args.capture, args.name)
    if args.command == "rules":
        return _rules(notices=args.notices)
    if args.command == "capabilities":
        return _capabilities(args.path)
    if args.command == "capability-diff":
        return _capability_diff(args.base, args.head)
    if args.command == "inventory":
        if not args.path.is_dir():
            raise ValueError(f"not a folder: {args.path}")
        try:
            result = run_inventory(args.path)
        except (FileNotFoundError, NotADirectoryError) as error:
            print(f"martian scanner: not a folder: {error}", file=sys.stderr)
            return 2
        return _print(result)
    if args.command == "bundle":
        try:
            if args.scratch is not None:
                return _print(scan_bundle(args.archive, args.scratch))
            with tempfile.TemporaryDirectory(prefix="martian-scan-") as scratch:
                return _print(scan_bundle(args.archive, Path(scratch)))
        except (BundleError, FileNotFoundError, IsADirectoryError) as error:
            print(f"martian scanner: cannot unpack: {error}", file=sys.stderr)
            return 2
    return 2  # unreachable: argparse requires a command


def _scan(
    args: argparse.Namespace,
    allow: tuple[str, ...],
    versions: dict[str, str],
    policy: CredibilityPolicy | None,
    allowed: AllowedSources,
) -> int:
    if args.max_requests < 1 or args.fetch_depth < 0 or (args.fetch_depth and not args.resolve):
        raise ValueError("use a positive request budget and a nonnegative fetch depth with --resolve")
    if args.source_version and not args.registry:
        raise ValueError("--version requires --registry")
    if args.subpath and args.registry != "skill":
        raise ValueError("--subpath requires --registry skill")
    if args.list_servers and not allow:
        raise ValueError("--list-servers requires --allow-host for the approved MCP host")
    if args.model is not None and args.model.strip() == "":
        raise ValueError("a model identifier is required")
    analyst = OpenAIAnalyst(args.model) if args.model else None
    network = bool(args.registry or args.resolve or args.list_servers)
    settings = ResolverSettings(
        max_requests=args.max_requests,
        network_path=os.environ.get(NETWORK_PATH_ENV, "").strip() or "Martian SDK",
        lookups=args.resolve,
        allow_hosts=allow,
        proxy=args.proxy,
        advisory_db=str(args.advisory_db) if args.advisory_db else None,
    )
    token = os.environ.get(GITHUB_TOKEN_ENV, "").strip() if network else ""
    transport = egress_transport(lookups=args.resolve, allow=allow, proxy=args.proxy)
    session = (
        Session(transport, replace(settings, credentials={"github": token} if token else {}))
        if args.resolve or args.advisory_db
        else None
    )
    fetcher = (
        Fetcher(transport, FetchSettings(max_depth=args.fetch_depth, network_path=settings.network_path))
        if args.fetch_depth
        else None
    )
    lookup = (
        Session(egress_transport(lookups=True, allow=allow, proxy=args.proxy), replace(settings, lookups=True))
        if args.list_servers
        else None
    )
    with tempfile.TemporaryDirectory(prefix="martian-source-") as tmp:
        source = None
        path = Path(args.path)
        if args.registry:
            spec = {"type": args.registry, "name": args.path, "version": args.source_version}
            if args.registry == "skill":
                if args.path.count("/") != 1 or not all(args.path.split("/")):
                    raise ValueError("skill source requires owner/repository")
                spec = {"type": "skill", "repository": args.path, "ref": args.source_version, "path": args.subpath}
            registry = Session(
                egress_transport(lookups=True, allow=allow, proxy=args.proxy),
                replace(
                    settings, lookups=True, credentials={"github": token} if token and args.registry == "skill" else {}
                ),
            )
            path = Path(tmp)
            source = fetch_source(spec, registry, path)
        scanned = run_scan(
            path,
            session=session,
            min_maturity=Maturity(args.min_maturity),
            servers=lookup,
            agent_in_ci=args.agent_in_ci,
            client_versions=versions,
            credibility_policy=policy,
            allowed=allowed,
            fetcher=fetcher,
            analyst=analyst,
        )
    report = scanned.report
    data = report.to_json()
    if source:
        data["source"] = {
            "type": source.type,
            "resolved": dict(source.resolved),
            "receipts": [x.to_json() for x in source.receipts],
        }
    if args.list_servers:
        data["servers"] = [
            a.to_json() for a in scanned.result.artifacts if a.fact("listing") is not None or a.scope.value == "remote"
        ]
    if args.format == "html":
        from martian.scanner.html import render

        output = render(report)
    elif args.format == "text":
        cov = report.coverage
        lines = [
            report.digest,
            f"{cov.files.files_read} files, {len(report.findings)} findings, "
            f"{len(cov.files.skipped)} skipped, {len(cov.files.not_inspected)} uninspected, "
            f"{cov.references_not_attempted} unchecked references, {cov.references_unresolved} unresolved, "
            f"model analysis: {cov.analysis.state.value}",
        ]
        lines.extend(
            f"{f.severity.value}  L{int(f.evidence_level)}  {f.rule_id}  {ascii(f.path)}:{f.line_start}  {f.title}"
            for f in report.findings
        )
        output = "\n".join(lines) + "\n"
    else:
        output = json.dumps(data, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(output)
    else:
        sys.stdout.write(output)
    if source and source.resolved.get("not_unpacked"):
        print("The registry archive contained refused members", file=sys.stderr)
        return 2
    coverage = report.coverage
    if args.model and (
        coverage.analysis.state != AnalysisState.RAN or coverage.analysis.not_run or coverage.analysis.not_fully_read
    ):
        print("Model review incomplete. Inspect coverage.analysis.", file=sys.stderr)
        return 2
    if args.require_references and (coverage.references_unresolved or coverage.references_not_attempted):
        return 2
    return gate(report, args.fail_on) if args.fail_on else 0


def _bom(path: Path) -> int:
    try:
        result, files = read_inventory(path)
    except (FileNotFoundError, NotADirectoryError) as error:
        print(f"martian scanner: not a folder: {error}", file=sys.stderr)
        return 2
    extraction = extract_references(result.artifacts, files, not_inspected=result.coverage.not_inspected)
    bom = to_cyclonedx(replace(result, artifacts=extraction.artifacts), subject=path.resolve().name)
    json.dump(bom, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _capabilities(path: Path) -> int:
    from martian.scanner.agentcode.report import capability_report

    try:
        result = run_inventory(path)
    except (FileNotFoundError, NotADirectoryError) as error:
        print(f"martian scanner: not a folder: {error}", file=sys.stderr)
        return 2
    json.dump(capability_report(result.artifacts, graph=True), sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _capability_diff(base: Path, head: Path) -> int:
    from martian.scanner.agentcode.report import capability_diff, capability_report

    try:
        before = capability_report(run_inventory(base).artifacts)
        after = capability_report(run_inventory(head).artifacts)
    except (FileNotFoundError, NotADirectoryError) as error:
        print(f"martian scanner: not a folder: {error}", file=sys.stderr)
        return 2
    json.dump(capability_diff(before, after), sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _tools(capture: Path, name: str | None) -> int:
    try:
        data = capture.read_bytes()
    except OSError as error:
        print(f"martian scanner: cannot read {capture}: {error}", file=sys.stderr)
        return 2
    artifacts = parse_tool_list(SourceFile(capture.name, data), server_name=name)
    json.dump([artifact.to_json() for artifact in artifacts], sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _rules(*, notices: bool) -> int:
    rule_set = default_rule_set()
    if notices:
        imported = [rule_set.entry(pack) for pack in rule_set.packs if rule_set.entry(pack).origin == "imported"]
        if not imported:
            print("No rule pack is imported; every shipped pack is first-party.")
        for entry in imported:
            print(f"== {entry.file}: {entry.source} {entry.path} at {entry.commit} ({entry.licence})")
            print((NOTICES_DIR / str(entry.notice)).read_text("utf-8").rstrip())
        return 0
    packs = []
    for pack in rule_set.packs:
        entry = rule_set.entry(pack)
        version = rule_set.version_of(pack.pack_id)
        packs.append(
            {
                "pack": pack.pack_id,
                "version": version.version if version is not None else None,
                "sha256": version.sha256 if version is not None else None,
                "file": entry.file,
                "origin": entry.origin,
                "licence": entry.licence,
                "source": entry.source,
                "commit": entry.commit,
                "rules": [
                    {
                        "id": rule.rule_id,
                        "kind": rule.kind.value,
                        "category": rule.meta.category.value,
                        "severity": rule.meta.severity.value,
                        "max_level": int(rule.meta.max_level),
                        "maturity": rule.maturity.value,
                    }
                    for rule in pack.rules
                ],
            }
        )
    excluded = [
        {"source": item.source, "url": item.url, "licence": item.licence, "reason": item.reason}
        for item in rule_set.register.excluded
    ]
    json.dump({"packs": packs, "excluded": excluded}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _print(result: ScanResult) -> int:
    json.dump(result.to_json(), sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
