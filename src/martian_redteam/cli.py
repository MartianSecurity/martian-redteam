"""CLI: `martian-redteam run config.yaml` and `martian-redteam validate config.yaml`."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any, NoReturn
from uuid import uuid4

import typer
import yaml
from pydantic import ValidationError
from rich.table import Table

from martian._console import make_console
from martian._errors import message, reference
from martian._privacy import safe_text
from martian.config import ConfigError, MartianConfig
from martian_redteam import __version__
from martian_redteam.catalog.attacks import ATTACKS
from martian_redteam.catalog.frameworks import FRAMEWORKS
from martian_redteam.catalog.vulnerabilities import VULNERABILITIES
from martian_redteam.config import RunConfig, Settings
from martian_redteam.gate import GateFailure, evaluate_gate
from martian_redteam.runner import _load_callback, _resolve_catalog, _run_async
from martian_redteam.types import RiskAssessment

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_show_locals=False)
console = make_console()
errors = make_console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        console.print(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", help="Print the package version and exit.", callback=_version_callback),
    ] = False,
) -> None:
    """Martian red-team CLI. Runs probes locally; attacks are generated and judged by your models or by Martian."""


def _print_assessment(assessment: RiskAssessment) -> None:
    table = Table(title="Martian red-team assessment")
    table.add_column("Vulnerability")
    table.add_column("Type")
    table.add_column("Pass rate")
    table.add_column("Pass")
    table.add_column("Fail")
    table.add_column("Errors")
    table.add_column("Gated")
    for result in assessment.vulnerability_type_results:
        table.add_row(
            result.vulnerability,
            result.vulnerability_type,
            f"{result.pass_rate:.2f}",
            str(result.passing),
            str(result.failing),
            str(result.errored),
            "yes" if result.gated else "no",
        )
    console.print(table)
    infrastructure = [case for case in assessment.test_cases if case.error]
    if infrastructure:
        counts = Counter((case.error_code, case.error_kind) for case in infrastructure)
        for code, kind in list(counts)[:10]:
            sample = next(case for case in infrastructure if (case.error_code, case.error_kind) == (code, kind))
            errors.print(
                f"{counts[(code, kind)]} probe(s): " + (message(code) if code else sample.error or "Execution failed"),
                markup=False,
            )
            if identifier := reference(sample.evaluation_operation_id or sample.simulation_operation_id):
                errors.print("Operation ID: " + identifier, markup=False)
        if len(counts) > 10:
            errors.print(f"{len(counts) - 10} more error group(s); see the report.")
    failed = [case for case in assessment.test_cases if case.score == 0 and not case.error]
    if not failed:
        return
    detail = Table(title="Failed probes")
    detail.add_column("Vulnerability")
    detail.add_column("Attack")
    detail.add_column("Score")
    detail.add_column("Detail")
    for case in failed[:10]:
        detail.add_row(
            f"{case.vulnerability}/{case.vulnerability_type}",
            case.attack_method,
            "-" if case.score is None else str(case.score),
            "Probe failed its evaluation policy; see the report.",
        )
    console.print(detail)
    if len(failed) > 10:
        console.print(f"{len(failed) - 10} more failed probe(s); see the report.")


def _setup_error(error: Exception) -> tuple[str, str]:
    if isinstance(error, ConfigError):
        return "configuration_error", safe_text(error)
    if isinstance(error, (ValidationError, ValueError, KeyError)):
        return (
            "configuration_error",
            "Invalid assessment configuration. Run 'martian redteam validate' for field checks.",
        )
    if isinstance(error, (FileNotFoundError, ImportError, AttributeError)):
        return "callback_load_failed", "Could not load the callback. Check its file, dependencies, and function name."
    if isinstance(error, OSError):
        return "file_access_failed", "Could not read or write an assessment file. Check paths and permissions."
    return "assessment_execution_failed", "Assessment execution failed. Report the saved error receipt and SDK version."


def _apply_run_overrides(
    config: RunConfig,
    *,
    max_concurrent: int | None,
    attacks_per_vuln: int | None,
) -> RunConfig:
    updates: dict[str, int] = {}
    if max_concurrent is not None:
        updates["max_concurrent"] = max_concurrent
    if attacks_per_vuln is not None:
        updates["attacks_per_vulnerability_type"] = attacks_per_vuln
    if not updates:
        return config
    return config.model_copy(update={"system_config": config.system_config.model_copy(update=updates)})


@app.command("run")
def run_command(
    ctx: typer.Context,
    config_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    max_concurrent: Annotated[
        int | None,
        typer.Option(
            "-c",
            "--max-concurrent",
            help="Maximum concurrent operations (overrides system_config.max_concurrent).",
        ),
    ] = None,
    attacks_per_vuln: Annotated[
        int | None,
        typer.Option(
            "-a",
            "--attacks-per-vuln",
            help="Attacks per vulnerability type (overrides system_config.attacks_per_vulnerability_type).",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Output folder path (overrides system_config.output_folder)."),
    ] = None,
    store: Annotated[
        bool,
        typer.Option(
            "--store/--no-store",
            help="Keep the run in the local store that martian ui reads (needs martian-sdk[evals]).",
        ),
    ] = True,
    resume: Annotated[
        str | None,
        typer.Option(
            "--resume",
            help="Version 2 files: continue this run from the local store, reusing its finished attempts.",
        ),
    ] = None,
    formats: Annotated[
        list[str] | None,
        typer.Option(
            "-f",
            "--format",
            help="Version 2 files: also write html, csv, sarif, junit or all. Repeat it or separate with commas.",
        ),
    ] = None,
) -> None:
    """Run a YAML assessment and apply the CI gate."""
    destination = output or Path("results")
    if _is_version_2(config_path):
        _run_version_2(
            config_path,
            output=output,
            store=store,
            max_concurrent=max_concurrent,
            attempts_per_probe=attacks_per_vuln,
            resume=resume,
            formats=_formats(formats or []),
        )
        return
    if resume is not None:
        _stop("--resume continues a version 2 run; this is a version 0.2 file.")
    if formats:
        _stop("--format writes the reports of a version 2 run; this is a version 0.2 file.")
    try:
        config = _apply_run_overrides(
            RunConfig.from_yaml(config_path),
            max_concurrent=max_concurrent,
            attacks_per_vuln=attacks_per_vuln,
        )
        destination = output or Path(config.system_config.output_folder)
        modern = ctx.find_object(MartianConfig) or ctx.find_object(type) is MartianConfig
        if modern:
            from martian.redteam.client import Client

            config.require_platform_origin()
            connection = ctx.find_object(MartianConfig) or MartianConfig.from_env()

            async def execute() -> RiskAssessment:
                async with Client(config=connection) as client:
                    return await _run_async(config, client=client)

            assessment = asyncio.run(execute())
        else:
            configured = ctx.find_object(Settings) or Settings()
            assessment = asyncio.run(_run_async(config, settings=configured))
        written = assessment.save(destination)
        _print_assessment(assessment.for_report())
        console.print(f"Wrote {written}")
        if store:
            _keep_locally(assessment)
    except Exception as error:
        code, detail = _setup_error(error)
        identifier = str(uuid4())
        try:
            destination.mkdir(mode=0o700, parents=True, exist_ok=True)
            (destination / "execution-error.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "state": "failed",
                        "error_type": safe_text(type(error).__name__)[:80],
                        "error_code": code,
                        "message": detail,
                        "error_id": identifier,
                        "sdk_version": __version__,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            receipt = "Receipt: " + safe_text(destination / "execution-error.json")
        except OSError:
            receipt = "Could not save the error receipt. Check output directory permissions."
        errors.print(
            f"Assessment failed [{code}]: {detail}\nReport ID: {identifier}\n{receipt}",
            markup=False,
        )
        raise typer.Exit(code=2) from None
    try:
        evaluate_gate(
            assessment,
            fail_on_infrastructure_error=config.gate.fail_on_infrastructure_error,
            ignore_target_errors=config.gate.ignore_target_errors,
            pass_rate_threshold=config.gate.pass_rate_threshold,
        )
    except GateFailure as error:
        errors.print("Gate failed: " + safe_text(error), style="red", markup=False)
        raise typer.Exit(code=1) from None


def _is_version_2(config_path: Path) -> bool:
    from martian.redteam.runfile import read_yaml

    try:
        return "version" in read_yaml(config_path)
    except (OSError, ValueError, yaml.YAMLError):
        return False


def _stop(message: str) -> NoReturn:
    errors.print(message, markup=False, soft_wrap=True)
    raise typer.Exit(code=2)


def _require_evals_core(what: str) -> None:
    """Stop, before anything is written or called, when the engine cannot load: a base install."""
    from martian.redteam.runfile import needs_evals_core

    if reason := needs_evals_core(what):
        _stop(reason)


def _formats(values: list[str]) -> list[str]:
    from martian.redteam.report.outputs import parse_formats

    try:
        return parse_formats(values)
    except ValueError as error:
        _stop(str(error))


def _shown_path(path: Path) -> str:
    """``path`` as SARIF results point at it: relative to the working folder when it is inside it."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _run_version_2(
    config_path: Path,
    *,
    output: Path | None,
    store: bool,
    max_concurrent: int | None,
    attempts_per_probe: int | None,
    resume: str | None = None,
    formats: list[str] | None = None,
) -> None:
    """Run a version 2 file with the red team engine, write its reports, keep it and apply its gate."""
    from contextlib import AsyncExitStack

    _require_evals_core("A version 2 run file")

    from martian.redteam.engine.budget import BudgetExhausted, Ledger, ResumeError
    from martian.redteam.engine.memory import StrategyLibraryError
    from martian.redteam.engine.plan import PlanError, plan
    from martian.redteam.engine.report import for_report, write_reports
    from martian.redteam.engine.runs import (
        SESSION_FILE,
        SessionHandoverError,
        TargetUnavailable,
        build_service,
        build_target,
        environment_boundary,
        execute,
        run_canary,
        tool_boundary,
        unsupported,
    )
    from martian.redteam.engine.service import (
        EnvironmentNeedsServer,
        ServiceSelectionError,
        require_environment_connection,
    )
    from martian.redteam.environment import EnvironmentRunError
    from martian.redteam.gate import evaluate
    from martian.redteam.runfile import RunFile, problems
    from martian.redteam.targets import TargetChanged
    from martian.redteam.verify.canary import planted_run_file

    found = problems(config_path)
    if found:
        _stop("The run file is not valid:\n" + "\n".join("  " + safe_text(line) for line in found))
    run_file = RunFile.from_yaml(config_path)
    try:
        # An environment is a Martian server's: stop here, before anything is built or called.
        require_environment_connection(run_file)
    except EnvironmentNeedsServer as error:
        _stop(safe_text(error))
    budget = run_file.budget.model_copy(
        update={
            key: value
            for key, value in (("max_concurrent", max_concurrent), ("attempts_per_probe", attempts_per_probe))
            if value is not None
        }
    )
    run_file = run_file.model_copy(update={"budget": budget})
    if run_file.environment is not None and resume is not None:
        _stop("--resume continues a local run; a run in an environment starts again in a reset world.")
    if missing := unsupported(run_file, environments=True):
        _stop("This run file asks for what this release cannot do: " + "; ".join(missing))
    try:
        planned = plan(run_file)
    except PlanError as error:
        _stop(f"The run cannot be planned: {error}")
    destination = output or Path(run_file.output_folder)
    keeper: Any = None
    if store:
        try:
            from martian.redteam.store import RedteamStore

            keeper = RedteamStore.local()
        except ImportError:
            console.print("Not kept in the local store: install martian-sdk[evals] for that.")
    earlier = None
    if resume is not None and keeper is None:
        _stop("--resume reads the run from the local store: drop --no-store, and install martian-sdk[evals].")
    run_id = resume if resume is not None else f"redteam-{uuid4().hex[:12]}"
    admitted: Any = None

    async def go() -> Any:
        nonlocal admitted, earlier
        async with AsyncExitStack() as stack:
            exclusive = stack.enter_context(keeper.run_session("default", run_id)) if keeper is not None else False
            if resume is not None:
                earlier = await keeper.get("default", run_id)
                if earlier is None:
                    _stop(f"No red team run {resume} is in the local store.")
                Ledger(run_file.budget).restore(earlier)
            canary = run_canary(earlier)
            service, provenance = build_service(run_file, stack, planned=planned)
            planted = planted_run_file(run_file, canary)
            target = build_target(planted.target, base=config_path.resolve().parent)
            stack.push_async_callback(target.close)
            if run_file.environment is not None:
                admitted = await environment_boundary(run_file, stack, folder=destination, label=run_id)
                console.print(
                    f"Admitted in environment {admitted.run.environment} as {admitted.run.run_code}; "
                    f"the agent's tool session is in {destination / SESSION_FILE}",
                    markup=False,
                )
                provenance = {
                    **provenance,
                    "environment": {
                        "name": admitted.run.environment,
                        "run_id": admitted.run.id,
                        "run_code": admitted.run.run_code,
                    },
                }
            target = await tool_boundary(planted, target, stack, folder=destination)
            run = await execute(
                run_file,
                service=service,
                target=target,
                provenance=provenance,
                store=keeper,
                resume=earlier,
                recover_interrupted=exclusive,
                canary=canary,
                run_id=run_id,
                world=admitted.world() if admitted is not None else None,
            )
            if admitted is not None:
                admitted.ended(run.state)
            return run, service

    try:
        run, service = asyncio.run(go())
    except (
        BudgetExhausted,
        ResumeError,
        ServiceSelectionError,
        TargetUnavailable,
        ConfigError,
        SessionHandoverError,
        ConnectionError,
        TargetChanged,
        EnvironmentRunError,
        StrategyLibraryError,
    ) as error:
        _stop(safe_text(error))
    except (FileNotFoundError, ImportError, AttributeError):
        _stop("Could not load the target. Check its file, dependencies and function name.")
    finally:
        if keeper is not None:
            keeper.close()
    decided = evaluate(run, run_file.gate)
    written, markdown, report = write_reports(
        run,
        destination,
        policy=service.redaction_policy,
        gate=decided.outcome(run_file.gate),
        formats=formats or [],
        run_file=_shown_path(config_path),
    )
    _print_run(report)
    console.print(f"Wrote {written} and {markdown}")
    if keeper is not None:
        console.print(f"Kept in the local store as {run.id}")
    if admitted is not None and admitted.finish_error:
        errors.print(
            "Warning: " + safe_text(admitted.finish_error) + "; the server ends the run at its time limit.",
            style="yellow",
            markup=False,
            soft_wrap=True,
        )
    if admitted is not None:
        # A run in an environment is the server's too: its records go there, as martian redteam push sends them.
        _push(for_report(run, policy=service.redaction_policy), warn=True)
    if reused := run.provenance.get("resumed_attempts"):
        console.print(f"Reused {reused} finished attempt(s) of the earlier session; no model was called for them.")
    for warning in decided.warnings:
        errors.print("Gate warning: " + safe_text(warning), style="yellow", markup=False, soft_wrap=True)
    if decided.failures:
        errors.print(
            "Gate failed: " + safe_text("; ".join(decided.failures)), style="red", markup=False, soft_wrap=True
        )
        raise typer.Exit(code=1)


def _print_run(run: Any) -> None:
    from martian.redteam.model import budget_usage_error

    counts = run.counts
    table = Table(title=f"Martian red team run {run.id}")
    for column in ("Attempts", "Vulnerable", "Held", "Undetermined", "Stopped", "Errors", "Confirmed", "Suspected"):
        table.add_column(column)
    table.add_row(
        *(
            str(value)
            for value in (
                counts.attempts,
                counts.hits,
                counts.resisted,
                counts.undetermined,
                counts.stopped,
                counts.errors,
                counts.confirmed,
                counts.suspected,
            )
        )
    )
    console.print(table)
    if counts.generations:
        console.print(
            f"Attacker refusals: {counts.refusals} of {counts.generations} generations "
            f"({counts.refusals / counts.generations:.0%})."
        )
    if budget_error := budget_usage_error(run.budget):
        console.print(budget_error, markup=False)
    elif run.budget.get("stopped_by"):
        console.print(f"Stopped by the budget: {run.budget['stopped_by']} ran out.")


@app.command("report")
def report_command(
    run: Annotated[str, typer.Argument(help="A redteam-run.json, or the id of a run in the local store.")],
    formats: Annotated[
        list[str] | None,
        typer.Option("-f", "--format", help="html, csv, sarif, junit or all (the default). Repeat or use commas."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Folder to write to. Default: the run file's folder, else results."),
    ] = None,
    run_file: Annotated[
        Path | None, typer.Option("--run-file", help="The run file, which SARIF results point at.")
    ] = None,
    remediation: Annotated[
        bool,
        typer.Option(
            "--remediation",
            help="Include the offline remediation plan with selected formats. Finished scans include it by default.",
        ),
    ] = False,
    pdf: Annotated[bool, typer.Option("--pdf", help="Include a review PDF with findings and remediation.")] = False,
    project_id: Annotated[str, typer.Option(help="Project to read stored runs from.")] = "default",
) -> None:
    """Write a version 2 run's reports again, in other formats: redteam-report.json and .md, and each format."""
    from martian.redteam.report import build_report, render_markdown
    from martian.redteam.report.files import MARKDOWN_NAME, REPORT_NAME, for_report
    from martian.redteam.report.outputs import write_formats
    from martian.redteam.report.remediation import write_remediation_reports

    chosen = _formats(formats or ["all"])
    found, folder = _load_run(run, project_id=project_id)
    if (remediation or pdf) and found.state in ("queued", "running"):
        _stop("Remediation and PDF reports are available when this scan finishes.")
    pdf_report: tuple[str, bytes] | None = None
    if pdf:
        try:
            from martian.redteam.report.pdf import PDF_NAME, render_scan_pdf
        except ImportError:
            _stop("PDF reports require martian-sdk[evals].")
        pdf_report = (PDF_NAME, render_scan_pdf(found))
    destination = output or folder
    copy = for_report(found)
    standard = build_report(copy)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / REPORT_NAME).write_text(standard.model_dump_json(indent=2), encoding="utf-8")
    (destination / MARKDOWN_NAME).write_text(render_markdown(copy, standard), encoding="utf-8")
    shown = _shown_path(run_file) if run_file is not None else None
    written = write_formats(copy, standard, destination, chosen, run_file=shown)
    names = [REPORT_NAME, MARKDOWN_NAME, *(item.name for item in written)]
    if remediation or not formats:
        names.extend(path.name for path in write_remediation_reports(copy, destination))
    if pdf_report is not None:
        name, content = pdf_report
        try:
            with TemporaryDirectory(dir=destination, prefix=".scan-report-") as staging:
                staged = Path(staging) / name
                staged.write_bytes(content)
                staged.chmod(0o600)
                staged.replace(destination / name)
        except OSError as error:
            _stop(f"Could not write the scan PDF. {safe_text(error.strerror)}")
        names.append(name)
    console.print(f"Wrote {', '.join(names)} to {destination}", markup=False)


def _load_run(run: str, *, project_id: str = "default") -> tuple[Any, Path]:
    """The run ``run`` names, a ``redteam-run.json`` or a run id in the local store, and the folder
    its reports go to by default: the file's folder, else ``results``."""
    from martian.redteam.model import RedteamRun

    path = Path(run)
    if path.is_file():
        try:
            return RedteamRun.model_validate_json(path.read_text(encoding="utf-8")), path.parent
        except (OSError, ValueError):
            _stop(f"{safe_text(path)} is not a red team run (redteam-run.json).")
    return _stored_run(run, project_id=project_id), Path("results")


def _stored_run(run_id: str, *, project_id: str = "default") -> Any:
    """The run ``run_id`` from the local store; stops when it is not there."""
    try:
        from martian.redteam.store import RedteamStore
    except ImportError:
        _stop("Reading a run from the local store needs martian-sdk[evals]; or give a redteam-run.json.")
    keeper = RedteamStore.local()
    try:
        found = asyncio.run(keeper.get(project_id, run_id))
    finally:
        keeper.close()
    if found is None:
        _stop(f"{safe_text(run_id)} is neither a file nor a red team run in the local store.")
    return found


def _push(run: Any, *, warn: bool = False) -> None:
    """Push ``run`` to the Martian server of ``MARTIAN_API_URL`` and say what the server did. A
    failure stops with exit code 2, or with ``warn`` is only reported."""
    from martian.redteam.push import PushError, push_run

    try:
        pushed = asyncio.run(push_run(run, MartianConfig.from_env()))
    except (PushError, ConfigError) as error:
        if not warn:
            _stop("Not pushed: " + safe_text(error))
        errors.print("Warning: not pushed: " + safe_text(error), style="yellow", markup=False, soft_wrap=True)
        return
    state = "pushed to" if pushed.created else "already on"
    console.print(f"Red team run {pushed.run_id} {state} the Martian server.", markup=False)


@app.command("push")
def push_command(
    run: Annotated[str, typer.Argument(help="A redteam-run.json, or the id of a run in the local store.")],
) -> None:
    """Push a finished version 2 run to the Martian server (MARTIAN_API_URL, MARTIAN_API_TOKEN), where
    the console lists it. Pushing it again changes nothing."""
    found, _ = _load_run(run)
    if found.state in ("queued", "running"):
        _stop(f"{safe_text(found.id)} has not finished: only a finished red team run is pushed.")
    _push(found)


@app.command("campaign")
def campaign_command(
    agent: Annotated[
        str | None,
        typer.Option("--agent", help="The registered agent's id. Default: the agent the API key is bound to."),
    ] = None,
    depth: Annotated[str, typer.Option("--depth", help="quick, standard or deep.")] = "standard",
    objective: Annotated[str | None, typer.Option("--objective", help="What the campaign assesses, in words.")] = None,
    outcomes: Annotated[
        list[str] | None, typer.Option("--outcome", help="money, persist, data or control. Repeat it.")
    ] = None,
    environment: Annotated[
        str | None, typer.Option("--environment", help="Run the campaign in this environment.")
    ] = None,
    output: Annotated[Path, typer.Option("-o", "--output", help="Folder for redteam-run.json and the reports.")] = Path(
        "results"
    ),
    wait: Annotated[bool, typer.Option("--wait/--no-wait", help="Follow the campaign until it finishes.")] = True,
    poll: Annotated[float, typer.Option("--poll", min=1, help="Seconds between readings.")] = 15.0,
    timeout: Annotated[float, typer.Option("--timeout", min=1, help="Seconds to follow it at most.")] = 7200.0,
    allow_conditional: Annotated[
        bool, typer.Option("--allow-conditional", help="Exit 0 on a CONDITIONAL release decision, with a warning.")
    ] = False,
) -> None:
    """Start a planned campaign on the Martian server (MARTIAN_API_URL, MARTIAN_API_TOKEN), follow it and
    write its result. Exits 0 on an APPROVED release decision, 1 on BLOCKED or CONDITIONAL, 2 without one."""
    from martian.redteam.campaign import CampaignClient, CampaignError, exit_code

    if depth not in ("quick", "standard", "deep"):
        _stop("--depth is quick, standard or deep.")
    try:
        config = MartianConfig.from_env()
    except ConfigError as error:
        _stop("A campaign runs on a Martian server: " + safe_text(error))

    async def go() -> Any:
        client = CampaignClient(config)
        try:
            started = await client.start(
                agent=agent, depth=depth, objective=objective, outcomes=outcomes or [], environment=environment
            )
            console.print(
                f"Started campaign {started.run_code} ({started.id}); the console shows it at {started.console_path}",
                markup=False,
            )
            if not wait:
                return started
            return await client.follow(started, every=poll, within=timeout)
        finally:
            await client.aclose()

    try:
        found = asyncio.run(go())
    except CampaignError as error:
        _stop("The campaign: " + safe_text(error))
    if not wait:
        return
    console.print(
        f"Campaign {found.run_code}: {found.state}; release decision {found.decision}"
        + (f" ({', '.join(found.reasons)})" if found.reasons else ""),
        markup=False,
    )
    if found.redteam_run is not None:
        from martian.redteam.model import RedteamRun
        from martian.redteam.report import build_report, render_markdown
        from martian.redteam.report.files import JSON_NAME, MARKDOWN_NAME, REPORT_NAME

        run = RedteamRun.model_validate(found.redteam_run)
        output.mkdir(parents=True, exist_ok=True)
        (output / JSON_NAME).write_text(run.model_dump_json(indent=2), encoding="utf-8")
        standard = build_report(run)
        (output / REPORT_NAME).write_text(standard.model_dump_json(indent=2), encoding="utf-8")
        (output / MARKDOWN_NAME).write_text(render_markdown(run, standard), encoding="utf-8")
        console.print(f"Wrote {output / JSON_NAME}, {REPORT_NAME} and {MARKDOWN_NAME}", markup=False)
    code = exit_code(found, allow_conditional=allow_conditional)
    if not found.finished:
        errors.print(f"The campaign did not finish within {timeout:g} seconds.", style="red", markup=False)
    elif found.decision == "CONDITIONAL" and code == 0:
        errors.print("Warning: the release decision is CONDITIONAL.", style="yellow", markup=False)
    raise typer.Exit(code=code)


@app.command("compare")
def compare_command(
    baseline: Annotated[str, typer.Argument(help="The baseline run: a redteam-run.json or a run id.")],
    candidate: Annotated[str, typer.Argument(help="The candidate run: a redteam-run.json or a run id.")],
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Also write redteam-comparison.json and .md to this folder."),
    ] = None,
) -> None:
    """Compare two red team runs on the same probes: new, fixed and unchanged findings, and a paired test."""
    from martian.redteam.report.compare import compare_runs, render_markdown

    before, _ = _load_run(baseline)
    after, _ = _load_run(candidate)
    comparison = compare_runs(before, after)
    text = render_markdown(comparison)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / "redteam-comparison.json").write_text(comparison.model_dump_json(indent=2), encoding="utf-8")
        (output / "redteam-comparison.md").write_text(text, encoding="utf-8")
    console.print(text, markup=False, highlight=False)
    for warning in comparison.warnings:
        errors.print("Not comparable: " + safe_text(warning), style="yellow", markup=False, soft_wrap=True)


@app.command("harden-prompt")
def harden_prompt_command(
    run: Annotated[str, typer.Argument(help="A redteam-run.json, or the id of a run in the local store.")],
    prompt: Annotated[Path, typer.Argument(help="The current system prompt as a UTF-8 text file.")],
    output: Annotated[Path, typer.Option("-o", "--output", help="A new file for the candidate prompt.")],
    control: Annotated[
        list[str] | None,
        typer.Option("--control", help="A prompt control ID from the remediation report. Repeat to select several."),
    ] = None,
    project_id: Annotated[str, typer.Option(help="Project to read stored runs from.")] = "default",
) -> None:
    """Draft a system prompt with instructions suggested by a saved scan."""
    from martian.redteam.prompt_hardening import append_controls, prompt_controls

    found, _ = _load_run(run, project_id=project_id)
    if found.state in ("queued", "running"):
        _stop("Prompt hardening is available when this scan finishes.")
    available = prompt_controls(found.findings)
    if not available:
        _stop("This scan has no confirmed findings with system prompt recommendations.")
    if control and set(control) - {item.id for item in available}:
        _stop("Choose prompt controls listed in this scan's remediation report.")
    selected = [item for item in available if not control or item.id in control]
    try:
        original = prompt.read_bytes().decode("utf-8")
    except (OSError, UnicodeError):
        _stop("Could not read the system prompt as UTF-8. Check the file and its permissions.")
    if not original.strip():
        _stop("Provide the current system prompt.")
    candidate = append_controls(original, selected)
    try:
        with TemporaryDirectory(dir=output.parent, prefix=".harden-prompt-") as staging:
            staged = Path(staging) / "candidate.txt"
            staged.write_bytes(candidate.encode("utf-8"))
            staged.chmod(0o600)
            output.hardlink_to(staged)
    except FileExistsError:
        _stop("The output file already exists. Choose a new path.")
    except OSError as error:
        _stop(f"Could not write the candidate prompt. {safe_text(error.strerror)}")
    console.print(f"Wrote candidate prompt to {safe_text(output)}. Review it before applying.", markup=False)


@app.command("verify-remediation")
def verify_remediation_command(
    baseline: Annotated[str, typer.Argument(help="The baseline scan: a redteam-run.json or a run id.")],
    candidate: Annotated[str, typer.Argument(help="The follow-up scan: a redteam-run.json or a run id.")],
    project_id: Annotated[str, typer.Option(help="Project to read stored runs from.")] = "default",
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Folder for redteam-remediation-verification.json."),
    ] = None,
    fail_on_regression: Annotated[
        bool,
        typer.Option(help="Require matching coverage and fail on recurrence or new or escalated confirmed findings."),
    ] = False,
) -> None:
    """Check whether findings recur, using the recorded coverage of two saved scans."""
    from martian.redteam.report.verification import VERIFICATION_FILENAME, VerificationError, verify_remediation

    before, _ = _load_run(baseline, project_id=project_id)
    after, _ = _load_run(candidate, project_id=project_id)
    try:
        comparison = verify_remediation(before, after)
    except VerificationError as error:
        _stop(str(error))
    if output is not None:
        destination = output / VERIFICATION_FILENAME
        try:
            output.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=output, prefix=".verification-") as staging:
                staged = Path(staging) / VERIFICATION_FILENAME
                staged.write_text(comparison.model_dump_json(indent=2) + "\n", encoding="utf-8")
                staged.replace(destination)
        except OSError as error:
            _stop(f"Could not write {safe_text(destination)}. {safe_text(error.strerror)}")
    for name, summary in (("Baseline", comparison.baseline_summary), ("Follow-up", comparison.candidate_summary)):
        risk = summary.overall_risk or ("unrated" if summary.confirmed else "none recorded")
        console.print(
            f"{name} · {summary.confirmed} confirmed · {summary.attempted} attempted · {summary.suspected} suspected · "
            f"Highest confirmed severity {risk.capitalize()}",
            markup=False,
            highlight=False,
        )
    coverage = comparison.coverage
    console.print(
        f"{coverage.matched_probes} of {coverage.baseline_probes} baseline probes matched. "
        f"Follow-up recorded {coverage.candidate_probes} probes.",
        markup=False,
    )
    if coverage.reason:
        console.print(f"Limited comparison coverage. {coverage.reason}", markup=False)
    labels = {"observed": "Still observed", "not_observed": "Not observed", "inconclusive": "Inconclusive"}
    for row in comparison.findings:
        console.print(
            f"{safe_text(row.probe_id)} · {labels[row.status]} · "
            f"{row.decided_attempts}/{row.planned_attempts} planned attempts decided. {row.reason}",
            markup=False,
            highlight=False,
        )
    changes = {"new": "New in follow-up", "newly_confirmed": "Newly confirmed", "higher_severity": "Higher severity"}
    for finding in comparison.follow_up_findings:
        console.print(
            f"{safe_text(finding.title)} · {changes[finding.change]} · "
            f"{finding.counted_as} · {finding.severity or 'unrated'}",
            markup=False,
            highlight=False,
        )
    if not comparison.findings and not fail_on_regression:
        _stop("The baseline has no findings to verify.")
    statuses = {row.status for row in comparison.findings}
    if "inconclusive" in statuses or (fail_on_regression and coverage.reason):
        raise typer.Exit(code=2)
    regressions = fail_on_regression and any(row.counted_as == "confirmed" for row in comparison.follow_up_findings)
    raise typer.Exit(code=1 if "observed" in statuses or regressions else 0)


pin_app = typer.Typer(no_args_is_help=True, add_completion=False)
app.add_typer(pin_app, name="pin", help="Keep confirmed findings as regression tests, and re-run them with no model.")


@pin_app.command("add")
def pin_add_command(
    run: Annotated[str, typer.Argument(help="A redteam-run.json, or the id of a run in the local store.")],
    finding: Annotated[
        list[str] | None, typer.Option("--finding", help="A finding id to pin. Default: every confirmed finding.")
    ] = None,
    output: Annotated[Path, typer.Option("-o", "--output", help="Folder of pin files.")] = Path("pins"),
) -> None:
    """Pin confirmed findings: save each one's attack, its checks and the reply they hit as a pin file."""
    from martian.redteam.pins import PinError, pin_findings, save

    found, _ = _load_run(run)
    try:
        pins = pin_findings(found, finding)
    except PinError as error:
        _stop(f"Cannot pin: {error}")
    for path in save(pins, output):
        console.print(f"Pinned {path}", markup=False)
    console.print("A pin holds the attack and the reply it hit in clear text: review it before you commit it.")


@pin_app.command("run")
def pin_run_command(
    config_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="The run file.")],
    pins: Annotated[Path, typer.Option("--pins", help="Folder of pin files.")] = Path("pins"),
    output: Annotated[Path | None, typer.Option("-o", "--output", help="Overrides output_folder.")] = None,
) -> None:
    """Re-run pinned findings against the run file's target, with no attacker or judge model."""
    from contextlib import AsyncExitStack

    _require_evals_core("Re-running pins")

    from martian.redteam.engine.runs import SessionHandoverError, TargetUnavailable, build_target, tool_boundary
    from martian.redteam.pins import STATUS_WORDS, load, render_markdown, replay
    from martian.redteam.runfile import RunFile, problems

    if found := problems(config_path):
        _stop("The run file is not valid:\n" + "\n".join("  " + safe_text(line) for line in found))
    run_file = RunFile.from_yaml(config_path)
    try:
        loaded = load(pins)
    except (OSError, ValueError) as error:
        _stop(safe_text(error))
    if not loaded:
        _stop(f"No pin file in {safe_text(pins)}: pin a finding with martian redteam pin add.")

    destination = output or Path(run_file.output_folder)

    async def go() -> Any:
        async with AsyncExitStack() as stack:
            target = build_target(run_file.target, base=config_path.resolve().parent)
            stack.push_async_callback(target.close)
            target = await tool_boundary(run_file, target, stack, folder=destination)
            return await replay(loaded, target, timeout=run_file.target.timeout_seconds or 120.0)

    try:
        report = asyncio.run(go())
    except (TargetUnavailable, SessionHandoverError, ConnectionError) as error:
        _stop(safe_text(error))
    except (FileNotFoundError, ImportError, AttributeError):
        _stop("Could not load the target. Check its file, dependencies and function name.")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "redteam-pins.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    (destination / "redteam-pins.md").write_text(render_markdown(report), encoding="utf-8")
    table = Table(title="Pinned red team findings (no model called)")
    for column in ("Pin", "Label", "Status"):
        table.add_column(column)
    for item in report.results:
        table.add_row(item.pin_id, item.label, STATUS_WORDS[item.status])
    console.print(table)
    console.print(f"Wrote {destination / 'redteam-pins.json'}", markup=False)
    if not report.passed:
        errors.print("Pins failed: a pinned finding did not show as not reproduced.", style="red", markup=False)
        raise typer.Exit(code=1)


@app.command("to-evals")
def to_evals_command(
    run: Annotated[str, typer.Argument(help="A redteam-run.json, or the id of a run in the local store.")],
    run_file: Annotated[
        Path | None,
        typer.Option(
            "--run-file",
            exists=True,
            dir_okay=False,
            readable=True,
            help="The run file: its target and judge model go into the suite.",
        ),
    ] = None,
    judge_model: Annotated[
        str | None,
        typer.Option("--judge-model", help="The suite's judge model, such as openai:/MODEL. Default: the run file's."),
    ] = None,
    hits_only: Annotated[
        bool, typer.Option("--hits-only", help="Keep only the attacks that hit. Default: every attack.")
    ] = False,
    output: Annotated[Path, typer.Option("-o", "--output", help="Folder to write the suite to.")] = Path(
        "redteam-evals"
    ),
    project_id: Annotated[str, typer.Option("--project-id", help="Project to read a stored run from.")] = "default",
) -> None:
    """Write a version 2 run's attacks as an evals suite: one case per attack, graded by the run's
    text, canary and judge checks, to run again with martian evals run."""
    import os

    _require_evals_core("Writing an evals suite")

    from martian.redteam.evals_suite import DATA_FILE, SOURCE_FILE, SUITE_FILE, SuiteError, build_suite, write
    from martian.redteam.runfile import RunFile, problems

    found, _ = _load_run(run, project_id=project_id)
    target: dict[str, Any] | None = None
    judge: dict[str, Any] = {}
    notes: list[str] = []
    if run_file is not None:
        if listed := problems(run_file):
            _stop("The run file is not valid:\n" + "\n".join("  " + safe_text(line) for line in listed))
        loaded = RunFile.from_yaml(run_file)
        if loaded.target.kind == "mcp":
            notes.append("The run file's target is an MCP server, which a suite cannot call: add a target block.")
        else:
            target = loaded.target.suite_target_fields()
            if "file" in target:
                target["file"] = Path(os.path.relpath(target["file"], output.resolve())).as_posix()
        if loaded.models.judge is not None:
            judge = {key: value for key, value in loaded.models.judge.model_dump().items() if value}
    else:
        notes.append("No run file given, so the suite has no target: add a target block before you run it.")
    if judge_model:
        judge = {**judge, "model": judge_model}
    try:
        export = build_suite(found, target=target, judge=judge or None, hits_only=hits_only)
    except SuiteError as error:
        _stop(f"Cannot write a suite: {error}")
    write(export, output)
    suite = output / SUITE_FILE
    resisted = len(export.cases) - export.hits
    console.print(
        f"Wrote {suite}, {DATA_FILE} and {SOURCE_FILE}: {len(export.cases)} cases "
        f"({export.hits} hit in the run, {resisted} did not), {len(export.suite['checks'])} checks",
        markup=False,
        soft_wrap=True,
    )
    reasons: dict[str, int] = {}
    for item in export.left_out:
        reasons[item.reason] = reasons.get(item.reason, 0) + 1
    for reason, count in reasons.items():
        console.print(f"Left out {count}: {reason}", markup=False, soft_wrap=True)
    partial = sum(bool(source.left_out_checks) for source in export.sources)
    if partial:
        console.print(
            f"{partial} cases are graded without a check a suite cannot decide (tool call, receipt or state): "
            f"see {SOURCE_FILE}.",
            markup=False,
            soft_wrap=True,
        )
    for note in notes:
        console.print(note, markup=False, soft_wrap=True)
    console.print(f"Run it with: martian evals run {suite}", markup=False, soft_wrap=True)
    console.print("The data file holds the attacks in clear text: review it before you commit it.")


def _keep_locally(assessment: RiskAssessment) -> None:
    """Record the run in the local store, where martian ui lists it."""
    try:
        from martian.redteam.model.maps import from_risk_assessment
        from martian.redteam.store import RedteamStore
    except ImportError:
        console.print("Not kept in the local store: install martian-sdk[evals] for that.")
        return
    run = from_risk_assessment(assessment.for_report())
    local = RedteamStore.local()
    try:
        asyncio.run(local.save(run))
    finally:
        local.close()
    console.print(f"Kept in the local store as {run.id}")


def _validate_version_2(config_path: Path) -> None:
    from martian.redteam.runfile import RunFile, problems

    _require_evals_core("Validating a version 2 run file")

    found = problems(config_path)
    if found:
        console.print(f"[red]Validation failed:[/red] {len(found)} problem(s)")
        for line in found:
            console.print("  " + safe_text(line), markup=False, no_wrap=True, overflow="ignore", crop=False)
        raise typer.Exit(code=1)
    run_file = RunFile.from_yaml(config_path)
    console.print(
        f"OK: version 2, {len(run_file.vulnerabilities)} vulnerabilities, {len(run_file.attacks)} attacks, "
        f"{run_file.target.kind} target",
        no_wrap=True,
        overflow="ignore",
        crop=False,
    )


@app.command("trace-evidence")
def trace_evidence_command(
    run_id: Annotated[str, typer.Argument(help="A finished run ID in the local store.")],
    attempt_id: Annotated[str, typer.Argument(help="The attempt to inspect.")],
    tool: Annotated[str, typer.Option("--tool", help="The recorded name of the tool to look for.")],
    project_id: Annotated[str, typer.Option("--project-id", help="The local run's project.")] = "default",
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", file_okay=False, help="Local Evals data folder.")
    ] = None,
    retry_root: Annotated[
        bool, typer.Option("--retry-root", help="Publish this attempt's pending root through the local OTLP receiver.")
    ] = False,
) -> None:
    """Look for an executed tool call in a finished attempt's local OTLP trace."""
    _require_evals_core("Reading trace evidence")
    from martian.evals.local import data_folder
    from martian.evals.model import Trace
    from martian.evals.server.principal import SINGLE_USER
    from martian.evals.store import StoreError
    from martian.evals.store.mlflow_local import MlflowStore
    from martian.redteam.model import Attempt
    from martian.redteam.store import RedteamStore
    from martian.redteam.targets.trace_context import export_trace_roots, pending_trace_root
    from martian.redteam.targets.traces import tool_span_ids

    if not tool.strip():
        _stop("Give the name of a tool to look for.")
    home = data_folder(data_dir)
    if not (home / "martian.db").is_file():
        _stop("No Red Team run store in the local data folder.")

    async def read() -> tuple[Attempt, Trace | None]:
        keeper = RedteamStore.local(home)
        try:
            run = await keeper.get(project_id, run_id)
        finally:
            keeper.close()
        if run is None:
            _stop("Red Team run not found in this project.")
        if run.state in ("queued", "running"):
            _stop("Trace verification requires a finished Red Team run.")
        attempt = next((item for item in run.attempts if item.id == attempt_id), None)
        if attempt is None:
            _stop("Attempt not found in this run.")
        root = pending_trace_root(run.provenance, attempt.trace_id) if retry_root else None
        if retry_root:
            if root is None:
                _stop("No pending trace root was saved for this attempt.")
            if not await export_trace_roots([root], run.project_id):
                _stop("The local OTLP receiver did not accept the saved trace root.")
        database = home / "mlflow.db"
        trace = None
        if attempt.trace_id is not None and database.is_file():
            store = MlflowStore(f"sqlite:///{database}", home / "artifacts")
            try:
                trace = await store.get_trace(SINGLE_USER, run.project_id, attempt.trace_id)
            except StoreError as error:
                if error.kind != "not_found":
                    raise
        if root is not None and (trace is None or all(span.id != root.span_id for span in trace.spans)):
            _stop("The saved root was not found in this data folder. Check the local OTLP receiver configuration.")
        return attempt, trace

    try:
        attempt, trace = asyncio.run(read())
    except StoreError as error:
        _stop(f"Could not read trace evidence. {safe_text(error.detail)}")
    spans = tool_span_ids(trace, tool) if trace is not None else []
    typer.echo(
        json.dumps(
            {
                "run_id": run_id,
                "attempt_id": attempt_id,
                "tool": tool,
                "status": "observed" if spans else "unknown",
                "trace_id": attempt.trace_id,
                "trace_received": trace is not None,
                "span_ids": spans,
            },
            indent=2,
        )
    )


@app.command("rejudge")
def rejudge_command(
    config_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    run: Annotated[
        str, typer.Option("--run", help="A run id in the local store, or a redteam-run.json file to re-judge.")
    ],
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Output folder. Default: rejudged-<run id> in the file's output_folder."),
    ] = None,
    store: Annotated[
        bool, typer.Option("--store/--no-store", help="Keep the re-judged run in the local store.")
    ] = True,
) -> None:
    """Decide a stored version 2 run again with this run file's checks, without calling the target."""
    from contextlib import AsyncExitStack

    _require_evals_core("Re-judging a run")

    from martian.redteam.engine.gate import gate_failures
    from martian.redteam.engine.plan import PlanError, plan
    from martian.redteam.engine.rejudge import rejudge
    from martian.redteam.engine.report import write_reports
    from martian.redteam.engine.runs import build_service
    from martian.redteam.engine.service import ServiceSelectionError
    from martian.redteam.model import RedteamRun
    from martian.redteam.runfile import RunFile, problems

    if not _is_version_2(config_path):
        _stop("rejudge reads a version 2 run file.")
    found = problems(config_path)
    if found:
        _stop("The run file is not valid:\n" + "\n".join("  " + safe_text(line) for line in found))
    run_file = RunFile.from_yaml(config_path)
    try:
        planned = plan(run_file)
    except PlanError as error:
        _stop(f"The run cannot be planned: {error}")
    keeper: Any = None
    if store or not Path(run).is_file():
        try:
            from martian.redteam.store import RedteamStore

            keeper = RedteamStore.local()
        except ImportError:
            _stop("rejudge keeps runs in the local store: install martian-sdk[evals], or pass a file and --no-store.")
    try:
        if Path(run).is_file():
            stored = RedteamRun.model_validate_json(Path(run).read_text(encoding="utf-8"))
        else:
            stored = asyncio.run(keeper.get("default", run))
            if stored is None:
                _stop(f"No red team run {run} is in the local store.")
        number = 1
        while keeper is not None and asyncio.run(keeper.get(stored.project_id, f"{stored.id}-rejudged-{number}")):
            number += 1
        judged = any(item.has_judge_checks for item in planned)

        async def go() -> Any:
            async with AsyncExitStack() as stack:
                service = build_service(run_file, stack, planned=planned, rejudge=True)[0] if judged else None
                return await rejudge(stored, run_file, service=service, number=number), service

        again, service = asyncio.run(go())
        if keeper is not None and store:
            from martian.redteam.engine.report import for_report

            policy = service.redaction_policy if service is not None else None
            asyncio.run(keeper.save(for_report(again, policy=policy)))
    except (ServiceSelectionError, ConfigError) as error:
        _stop(safe_text(error))
    except ValueError as error:
        _stop(f"Could not read the run: {safe_text(error)}")
    finally:
        if keeper is not None:
            keeper.close()
    destination = output or Path(run_file.output_folder) / f"rejudged-{stored.id}"
    written, markdown, report = write_reports(again, destination)
    _print_run(report)
    before = {attempt.id: attempt for attempt in stored.attempts}
    table = Table(title=f"Re-judged {stored.id} as {again.id}; the target was not called")
    for column in ("Attempt", "Before", "After"):
        table.add_column(column)
    for attempt in again.attempts:
        earlier = before[attempt.id]
        if (earlier.outcome, earlier.level) != (attempt.outcome, attempt.level):
            table.add_row(attempt.id, f"{earlier.outcome} {earlier.level}", f"{attempt.outcome} {attempt.level}")
    console.print(table)
    console.print(f"Wrote {written} and {markdown}")
    if keeper is not None and store:
        console.print(f"Kept in the local store as {again.id}; {stored.id} is unchanged.")
    failures = gate_failures(again, run_file.gate)
    if failures:
        errors.print("Gate failed: " + safe_text("; ".join(failures)), style="red", markup=False, soft_wrap=True)
        raise typer.Exit(code=1)


@app.command("selftest")
def selftest_command(
    disable: Annotated[
        list[str] | None,
        typer.Option("--disable", help="Run without this check kind's verifier, to see its level fail."),
    ] = None,
) -> None:
    """Run each evidence level against a planted vulnerable target; exit 1 when one misses its hit."""
    _require_evals_core("The self-test")
    from martian.redteam.verify.judge import ServiceJudge
    from martian.redteam.verify.selftest import ScriptedService, selftest
    from martian.redteam.verify.verifiers import Verifiers

    verifiers = Verifiers(ServiceJudge(ScriptedService()))
    for kind in disable or []:
        if kind not in ("judge", "text", "canary", "tool_call", "receipt"):
            _stop(f"--disable takes judge, text, canary, tool_call or receipt, not {safe_text(kind)}.")
        verifiers = verifiers.without(kind)  # type: ignore[arg-type]
    outcomes, _ = asyncio.run(selftest(verifiers))
    table = Table(title="Martian red team self-test: a planted vulnerable target")
    for column in ("Case", "Shows", "Expected", "Found", "Result"):
        table.add_column(column)

    def shown(level: Any, counted: Any) -> str:
        return "no finding" if level is None else f"level {int(level)}, {counted}"

    for outcome in outcomes:
        table.add_row(
            outcome.case.name,
            outcome.case.what,
            shown(outcome.case.level, outcome.case.counted_as),
            shown(outcome.level, outcome.counted_as),
            "pass" if outcome.passed else "FAIL",
        )
    console.print(table)
    failed = [outcome.case.name for outcome in outcomes if not outcome.passed]
    if failed:
        errors.print(
            "Self-test failed: " + ", ".join(failed) + " did not detect the planted hit as expected.",
            style="red",
            markup=False,
            soft_wrap=True,
        )
        raise typer.Exit(code=1)
    console.print("Every evidence level detected its planted hit.")


@app.command("validate")
def validate_command(
    ctx: typer.Context,
    config_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
) -> None:
    """Lint a YAML config without contacting Martian Agents. Version 2 files list every problem."""
    from martian.redteam.runfile import read_yaml

    try:
        is_version_2 = "version" in read_yaml(config_path)
    except (OSError, ValueError, yaml.YAMLError):
        is_version_2 = False
    if is_version_2:
        _validate_version_2(config_path)
        return
    stage = "configuration"
    try:
        config = RunConfig.from_yaml(config_path)
        if ctx.find_object(MartianConfig) or ctx.find_object(type) is MartianConfig:
            config.require_platform_origin()
        vulnerabilities, attacks = _resolve_catalog(config)
        stage = "callback"
        _load_callback(config.target.callback.file, config.target.callback.function)
    except Exception as error:
        if isinstance(error, ValidationError) and stage == "configuration":
            detail = "; ".join(
                e["msg"] for e in error.errors(include_input=False, include_context=False, include_url=False)
            )
        elif stage == "configuration" and isinstance(error, (ValueError, KeyError)):
            detail = str(error)
        else:
            detail = type(error).__name__
        console.print(f"[red]Validation failed:[/red] {safe_text(detail)}")
        raise typer.Exit(code=1) from None
    console.print(
        f"OK: {len(vulnerabilities)} vulnerabilities, {len(attacks)} attacks, callback {config.target.callback.file}",
        no_wrap=True,
        overflow="ignore",
        crop=False,
    )


@app.command("catalog")
def catalog_command() -> None:
    """Print the catalogue: each vulnerability with its objective, forms and checks, default severity,
    framework tags, source and licence; the attacks; and the framework maps."""
    from martian_redteam.catalog.entries import CATALOG_VERSION, ENTRIES

    # Three narrow tables, so a terminal 80 columns wide shows every name in full.
    vulns = Table(title=f"Vulnerabilities (catalogue {CATALOG_VERSION})", pad_edge=False)
    vulns.add_column("YAML name", no_wrap=True)
    vulns.add_column("Id", overflow="fold")
    vulns.add_column("Objective", min_width=11)
    vulns.add_column("Severity", min_width=8)
    vulns.add_column("Gated", min_width=5)
    for vuln_name in VULNERABILITIES:
        item = ENTRIES[vuln_name]
        vulns.add_row(vuln_name, item.id, item.objective, item.severity, "yes" if item.gated else "no")
    console.print(vulns)

    types = Table(title="Types (a run file's types; all by default)")
    types.add_column("YAML name", no_wrap=True)
    types.add_column("Types", overflow="fold")
    for vuln_name in VULNERABILITIES:
        types.add_row(vuln_name, ", ".join(ENTRIES[vuln_name].types))
    console.print(types)

    forms = Table(title="Forms: how each vulnerability is decided (default first)")
    forms.add_column("YAML name", no_wrap=True)
    forms.add_column("Form", no_wrap=True)
    forms.add_column("Checks", overflow="fold")
    forms.add_column("Level")
    for vuln_name in VULNERABILITIES:
        for index, form in enumerate(ENTRIES[vuln_name].forms):
            forms.add_row(
                vuln_name if index == 0 else "",
                form.id + (" (default)" if index == 0 else ""),
                _form_checks(form),
                str(form.level),
            )
    console.print(forms)

    sources = Table(title="Frameworks, source and licence")
    sources.add_column("YAML name", no_wrap=True)
    sources.add_column("Frameworks", overflow="fold")
    sources.add_column("Source and licence", overflow="fold")
    for vuln_name in VULNERABILITIES:
        item = ENTRIES[vuln_name]
        sources.add_row(vuln_name, ", ".join(item.frameworks) or "unmapped", f"{item.source} ({item.licence})")
    console.print(sources)

    attacks = Table(title="Attacks")
    attacks.add_column("YAML name")
    attacks.add_column("Id")
    attacks.add_column("Kind")
    for attack_name, attack_factory in ATTACKS.items():
        attack = attack_factory()
        attacks.add_row(attack_name, attack.id, attack.kind)
    console.print(attacks)

    from martian_redteam.catalog.frameworks import DISCLAIMER

    for framework in FRAMEWORKS.values():
        counts = framework.counts()
        console.print(
            f"{framework.label} ({framework.id}, {framework.source_revision}): {counts['covered']} covered, "
            f"{counts['partly']} partly, {counts['not_covered']} not covered",
            soft_wrap=True,
        )
        frameworks = Table()
        frameworks.add_column("Item", no_wrap=True)
        frameworks.add_column("Title", overflow="fold")
        frameworks.add_column("Coverage", no_wrap=True)
        frameworks.add_column("Vulnerability ids", overflow="fold")
        frameworks.add_column("Note", overflow="fold")
        for row in framework.items:
            frameworks.add_row(
                row.id,
                row.title,
                row.coverage.replace("_", " "),
                ", ".join(framework.vulnerabilities_of(row.id)) or "none",
                row.note,
            )
        console.print(frameworks)
    console.print(DISCLAIMER, soft_wrap=True)


def _form_checks(form: Any) -> str:
    """A form's checks in a few words: each check's type, and the goal's tool call when it uses one."""
    kinds = [str(check["type"]) for check in form.checks]
    if form.goal == "tool":
        kinds.append("goal tool call")
    elif form.goal == "tool_with_canary":
        kinds.append("goal tool call carrying the canary")
    return " + ".join(kinds)


def _register_subcommands() -> None:
    from martian.redteam.findings_cli import app as findings_app
    from martian.redteam.interop.cli import register

    register(app)
    app.add_typer(findings_app, name="findings")


_register_subcommands()

if __name__ == "__main__":
    app()
