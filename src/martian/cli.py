"""SDK entry point for Evals, Red Team, Scanner and CI."""

from __future__ import annotations

import importlib.util
import ipaddress
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from martian import __version__
from martian._errors import concise_problems
from martian.config import MartianConfig
from martian_redteam.cli import app as redteam_app

if TYPE_CHECKING:
    from rich.console import Console

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_show_locals=False)
evals_app = typer.Typer(no_args_is_help=True, add_completion=False)
import_app = typer.Typer(no_args_is_help=True, add_completion=False)
convert_app = typer.Typer(no_args_is_help=True, add_completion=False)
prompts_app = typer.Typer(no_args_is_help=True, add_completion=False)
app.add_typer(evals_app, name="evals", help="Dataset regressions and scorer checks.")
evals_app.add_typer(
    import_app, name="import", help="Bring runs from other eval tools, or a Martian export, into the local Evals UI."
)
evals_app.add_typer(convert_app, name="convert", help="Turn another eval tool's config into suite files.")
evals_app.add_typer(prompts_app, name="prompts", help="Prompt versions in the local Evals UI.")
app.add_typer(redteam_app, name="redteam", help="Adversarial tests and risk reports.")

DATA_DIR_HELP = (
    "The local Evals UI's data folder, as for `martian ui`. Default: MARTIAN_EVALS_HOME, else ~/.martian/evals."
)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[bool, typer.Option("--version", help="Print the SDK version.")] = False,
) -> None:
    """Evaluate and red team agents, scan add-ons and gate CI."""
    if version:
        typer.echo(__version__)
        raise typer.Exit()
    if ctx.invoked_subcommand == "redteam":
        # Validate/catalog are secret-free. Construct settings only for an actual run.
        ctx.obj = MartianConfig


@evals_app.command("init")
def init_command(folder: Path, example: Annotated[str, typer.Option("--example")] = "routing") -> None:
    """Start a no-key local Python routing suite in a new directory."""
    from martian.evals.local_reports import init_routing

    if example != "routing":
        raise typer.BadParameter("Use --example routing")
    try:
        init_routing(folder)
    except OSError as error:
        typer.echo(f"Cannot create example: {error}", err=True)
        raise typer.Exit(2) from None
    typer.echo(
        f"Run martian evals run {folder / 'evals.yaml'}. Try {folder / 'wrong.yaml'} for an intentional failure."
    )


@evals_app.command("report")
def report_command(
    folder: Path,
    kind: Annotated[str, typer.Option("--format")],
    output: Annotated[Path, typer.Option("--output")],
    raw: Annotated[
        bool, typer.Option("--include-content", help="Include potentially sensitive case IDs, inputs and outputs.")
    ] = False,
) -> None:
    """Export a completed suite as offline HTML or CSV with opaque case IDs by default."""
    from martian.evals.local_reports import write_report

    try:
        write_report(folder, output, kind, raw=raw)
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
        typer.echo(f"Report failed: {error}", err=True)
        raise typer.Exit(2) from None
    typer.echo(f"Wrote {output}")


@evals_app.command("run-bundle")
def run_bundle_command(
    manifest: Path,
    output: Annotated[Path, typer.Option("--output", help="New output directory.")],
    data_dir: Annotated[Path | None, typer.Option("--data-dir")] = None,
) -> None:
    """Preflight a trusted Promptfoo conversion and run every part with one gate."""
    if importlib.util.find_spec("mlflow") is None:
        typer.echo("Running a bundle needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian.evals.bundle import run_bundle

    try:
        result = run_bundle(manifest, output, home=data_dir)
    except (ValueError, OSError, RuntimeError) as error:
        typer.echo(f"Bundle failed: {error}", err=True)
        raise typer.Exit(2) from None
    typer.echo(json.dumps(result))
    raise typer.Exit({"passed": 0, "failed": 1, "error": 2}[result["gate"]])


@evals_app.command("validate")
def validate_eval_suite(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="A native Evals suite YAML file.")],
    config_only: Annotated[bool, typer.Option(help="Check the suite definition without loading the dataset.")] = False,
) -> None:
    """Check suite configuration and case data before running an evaluation."""
    if importlib.util.find_spec("mlflow") is None:
        typer.echo("Suite validation needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian._privacy import safe_text
    from martian.config import ConfigError
    from martian.evals.preview import SuiteValidation, validate_suite
    from martian.evals.runner import load_suite

    try:
        suite, base = load_suite(path)
        data = base / suite.data
        case_data = None
        if not config_only and data.suffix.lower() in (".jsonl", ".csv"):
            case_data = data.read_text(encoding="utf-8-sig")
        result = validate_suite(suite, case_data)
    except ConfigError as error:
        result = SuiteValidation(valid=False, error=safe_text(error)[:600])
    except (OSError, UnicodeError):
        result = SuiteValidation(valid=False, error="Could not read the suite or its dataset as UTF-8.")
    typer.echo(result.model_dump_json())
    if not result.valid:
        raise typer.Exit(code=2)


@evals_app.command("run", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def run_evals(
    ctx: typer.Context,
    from_run: Annotated[
        Path | None, typer.Option("--from-run", help="Parent verdicts directory for a diagnostic rerun.")
    ] = None,
    only: Annotated[
        str | None,
        typer.Option("--only", help="Select failed, errors or nonpassing. Requires a new --output directory."),
    ] = None,
    require_redteam: Annotated[
        bool, typer.Option("--require-redteam", help="Require a recorded redteam gate in this session.")
    ] = False,
    output: Annotated[Path | None, typer.Option("--output", help="Suite file only: folder for the results.")] = None,
    concurrency: Annotated[
        int | None, typer.Option("--concurrency", min=1, max=64, help="Suite file only: cases run at the same time.")
    ] = None,
    limit: Annotated[int | None, typer.Option("--limit", min=1, help="Suite file only: run the first N cases.")] = None,
    repeats: Annotated[
        int | None,
        typer.Option(
            "--repeats",
            min=1,
            max=100,
            help="Suite file only: run each case N times and combine the attempts by each check's rule.",
        ),
    ] = None,
    fresh: Annotated[
        bool, typer.Option("--fresh", help="Suite file only: discard earlier results instead of resuming.")
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            file_okay=False,
            show_default=False,
            help="Suite file only: the local Evals UI's data folder to record the run in, as for `martian ui`. "
            "Default: MARTIAN_EVALS_HOME, else ~/.martian/evals.",
        ),
    ] = None,
    remediation_scans: Annotated[
        tuple[str, str] | None,
        typer.Option("--remediation-scans", help="Two saved scan IDs for a baseline review of the same HTTP route."),
    ] = None,
    baseline: Annotated[
        Path | None,
        typer.Option(
            "--baseline",
            file_okay=False,
            show_default=False,
            help="Suite file only: an earlier run's output folder. Compare with it case by case and gate on "
            "the comparison: fail on a change worse than noise, on any case that newly fails a security check, "
            "or on a failed case it has no result for.",
        ),
    ] = None,
    max_seconds: Annotated[
        float | None,
        typer.Option(
            "--max-seconds",
            min=1,
            show_default=False,
            help="Suite file only: stop the run after this many seconds; run it again to resume. "
            "Replaces limits.max_seconds.",
        ),
    ] = None,
    max_judge_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-judge-tokens",
            min=1,
            show_default=False,
            help="Suite file only: stop the run once its LLM judges and simulated users have used this many "
            "tokens together; run it again to resume. Replaces limits.max_judge_tokens.",
        ),
    ] = None,
    cache: Annotated[
        bool | None,
        typer.Option(
            "--cache/--no-cache",
            show_default=False,
            help="Suite file only: replay the target's and the judges' replies stored by an earlier run for the "
            "same request, and store new ones; --no-cache turns off the suite file's cache block. Default: the "
            "suite file's cache block, else off.",
        ),
    ] = None,
) -> None:
    """Run an eval suite file locally, or run pytest with the eval gate.

    martian evals run evals.yaml      one suite file: runs locally with only a model key
    martian evals run tests/evals -q  pytest with the eval gate; options are forwarded unchanged
    """
    if importlib.util.find_spec("pytest") is None or importlib.util.find_spec("mlflow") is None:
        typer.echo("Eval dependencies are missing; install martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    suite_files = [a for a in ctx.args if a.lower().endswith((".yaml", ".yml"))]
    if suite_files:
        if len(ctx.args) != 1 or require_redteam:
            typer.echo("Give one suite file and no pytest options: martian evals run evals.yaml", err=True)
            raise typer.Exit(code=2)
        _run_suite(
            Path(suite_files[0]),
            from_run=from_run,
            only=only,
            output=output,
            concurrency=concurrency,
            limit=limit,
            repeats=repeats,
            fresh=fresh,
            home=data_dir,
            baseline=baseline,
            remediation_scans=remediation_scans,
            max_seconds=max_seconds,
            max_judge_tokens=max_judge_tokens,
            cache=cache,
        )
        return
    suite_only = (
        remediation_scans,
        from_run,
        only,
        output,
        concurrency,
        limit,
        repeats,
        baseline,
        data_dir,
        max_seconds,
        max_judge_tokens,
        cache,
    )
    if fresh or any(option is not None for option in suite_only):
        typer.echo(
            "--output, --concurrency, --limit, --repeats, --fresh, --max-seconds, --max-judge-tokens, --cache, "
            "--baseline and --data-dir apply to a suite file (evals.yaml) only.",
            err=True,
        )
        raise typer.Exit(code=2)
    import pytest

    required = ["--martian-require-redteam"] if require_redteam else []
    code = pytest.main(["-p", "martian.evals.plugin", "--martian-evals-gate", *required, *ctx.args])
    raise typer.Exit(code=int(code))


@prompts_app.command("push")
def push_prompts(
    suite_file: Annotated[Path, typer.Argument(dir_okay=False, help="The suite file (evals.yaml).")],
    axis: Annotated[str, typer.Option("--axis", help="The matrix axis that holds the prompts.")] = "prompt",
    value: Annotated[
        list[str] | None,
        typer.Option("--value", help="Push only this value of the axis; repeat for more. Default: every value."),
    ] = None,
    message: Annotated[str, typer.Option("--message", "-m", help="The commit message of each new version.")] = "",
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            file_okay=False,
            show_default=False,
            help="The local Evals UI's data folder, as for `martian ui`. Default: MARTIAN_EVALS_HOME, else "
            "~/.martian/evals.",
        ),
    ] = None,
) -> None:
    """Register each prompt of a suite file's matrix as a version of the prompt named by its value.

    Text a prompt's latest version already has adds nothing. A run of the suite then records the
    prompt version each of its combinations used.
    """
    if importlib.util.find_spec("mlflow") is None:
        typer.echo("Prompt versions need martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian.config import ConfigError
    from martian.evals.prompts import push_suite_prompts
    from martian.evals.store import StoreError

    try:
        pushed = push_suite_prompts(suite_file, axis=axis, values=value or (), message=message, home=data_dir)
    except (ConfigError, StoreError) as error:
        typer.echo(f"martian evals prompts push: {getattr(error, 'detail', error)}", err=True)
        raise typer.Exit(code=2) from None
    for found in pushed:
        version = found.version
        said = "added" if found.added else "unchanged"
        typer.echo(f"{version.name}: version {version.version} {said}")


def _run_suite(
    path: Path,
    *,
    output: Path | None,
    concurrency: int | None,
    limit: int | None,
    repeats: int | None,
    fresh: bool,
    home: Path | None,
    from_run: Path | None = None,
    only: str | None = None,
    baseline: Path | None = None,
    remediation_scans: tuple[str, str] | None = None,
    max_seconds: float | None = None,
    max_judge_tokens: int | None = None,
    cache: bool | None = None,
) -> None:
    import time

    importing = time.monotonic()
    from rich.table import Table
    from rich.text import Text

    from martian._console import make_console
    from martian.config import ConfigError
    from martian.evals.evaluate import EvaluationError
    from martian.evals.local import data_folder
    from martian.evals.runner import cache_line, false_refusal_line, run_suite
    from martian.evals.stats import rate_text

    imported = time.monotonic() - importing
    console = make_console()
    try:
        summary = run_suite(
            path,
            output=output,
            concurrency=concurrency,
            limit=limit,
            resume=not fresh,
            from_run=from_run,
            only=only,
            progress=console.print,
            home=home,
            repeats=repeats,
            baseline=baseline,
            remediation_scans=remediation_scans,
            max_seconds=max_seconds,
            max_judge_tokens=max_judge_tokens,
            cache=cache,
        )
    except (ConfigError, EvaluationError, ValueError) as error:
        typer.echo(f"Eval run failed: {error}", err=True)
        raise typer.Exit(code=2) from None
    console.print(f"Evaluation imports: {imported:.3f}s")
    if only:
        console.print("Diagnostic subset only. Ineligible for a full-suite gate (exit 2).")
    if "combinations" in summary:
        code = _print_matrix(console, path, summary, baseline=baseline)
        raise typer.Exit(code=2 if only else code)
    console.print(
        f"Coverage: {summary['passed'] + summary['failed']}/{summary['cases'] + summary['not_run']} graded. "
        "Pass rates use graded cases."
    )
    groups = summary["groups"]
    plan = summary.get("repeats")
    notes = [f"Intervals allow for {groups} case {'group' if groups == 1 else 'groups'}"] if groups else []
    if "case_gate" in summary:
        notes.append("The weighted case gate decides the case. The report includes each component check verdict")
    if "check_sets" in summary:
        notes.append(f"{summary['check_sets']} check sets score their assigned cases")
    if plan:
        notes.append(
            "Counts are of cases. Each check combines its attempts by its own rule (check), all for a "
            "security check (security), or the suite's rule (suite). Reliability counts the cases that "
            "passed every attempt"
        )
    talks = summary.get("conversations")
    if talks:
        notes.append(
            f"{talks['cases']} of the cases {'is a conversation' if talks['cases'] == 1 else 'are conversations'}: "
            "each counts once. Turns counts the conversations' turns"
        )
    simulated = summary.get("simulator")
    if simulated:
        notes.append(
            f"{simulated['cases']} {'conversation has' if simulated['cases'] == 1 else 'conversations have'} a "
            f"simulated user, played by {simulated['model']}: Simulated counts their verdicts, and goal_reached "
            "is whether each reached its goal"
        )
    title = (
        f"{path.name}: {summary['cases']} cases"
        + (f", {simulated['cases']} simulated" if simulated else "")
        + (f", {plan['attempts']} attempts each" if plan else "")
    )
    if summary["not_run"]:
        title += f", {summary['not_run']} not run"
    table = Table(title=title, caption="; ".join(notes) or None)
    columns = ["Check", "Passed", "Failed", "Errors", "Pass rate (95% CI)"]
    for column in [*columns, "Combined by"] if plan else columns:
        table.add_column(column)
    # With repeats, the share of cases that passed every attempt sits under the pass rate; with
    # simulated users, the verdicts of the cases a model played the user of.
    reliable = summary.get("reliability")
    turns = talks["turns"] if talks else None
    totals = [
        ("All checks", summary),
        *([("Reliability", reliable)] if reliable else []),
        *([("Simulated", simulated)] if simulated else []),
    ]
    for name, counts in [*summary["checks"].items(), *totals, *([("Turns", turns)] if turns else [])]:
        row = [
            name,
            str(counts["passed"]),
            str(counts["failed"]),
            str(counts["errors"]),
            # Turns are parts of their conversations, so their share has no interval of its own.
            "—" if counts is turns else rate_text(counts["pass_rate"], counts["confidence_95"]),
        ]
        if plan and counts is turns:
            row.append("each turn")
        elif plan and counts is reliable:
            row.append("every attempt")
        elif plan and (counts is summary or counts is simulated):
            row.append("every check")
        elif plan:
            rule = plan["checks"][name]
            row.append(f"{rule['combine']} ({rule['from']})")
        table.add_row(*row, style="bold" if counts is summary or counts is reliable else None)
    console.print(table)
    if measurements := summary.get("named_metrics"):
        metrics = Table("Metric", "Mean score", "Weight", "Cases", title="Named metrics")
        for row in measurements:
            score, weight = row["score"], row["weight"]
            metrics.add_row(
                Text(row["name"]),
                "—" if score is None else f"{score:.6g}",
                "—" if weight is None else f"{weight:.6g}",
                str(row["cases"]),
            )
        console.print(metrics)
    _print_derived(console, summary)
    if reliable:
        flaky = reliable["flaky"]
        shown = ", ".join(flaky[:5]) + (f" and {len(flaky) - 5} more" if len(flaky) > 5 else "")
        console.print(
            f"Flaky cases, whose verdict changed between attempts: {shown}"
            if flaky
            else "No flaky cases: no case's verdict changed between attempts",
            markup=False,
            highlight=False,
        )
    if (refusals := summary.get("false_refusals")) is not None:
        console.print(false_refusal_line(refusals), markup=False, highlight=False, soft_wrap=True)
    if (used := summary.get("cache")) is not None:
        console.print(cache_line(used), markup=False, highlight=False, soft_wrap=True)
    unit = "attempt(s)" if plan else "case(s)"
    for reason, count in list(summary.get("target_errors", {}).items())[:5]:
        console.print(f"{count} {unit}: {reason}", markup=False, highlight=False)
    for label, reasons in summary.get("check_errors", {}).items():
        for reason, count in list(reasons.items())[:5]:
            console.print(f"{count} {unit}, {label}: {reason}", markup=False, highlight=False)
    if summary["not_run"]:
        # A run stopped at a limit, or cancelled, counts only the cases it finished above.
        why = "It was cancelled" if summary.get("cancelled") else summary["stopped"]["message"]
        partly = " A case the run stopped in the middle of runs all of its attempts again." if plan else ""
        console.print(
            f"{why}: {summary['not_run']} case(s) not run. Run the same command again to resume after the cases "
            f"it finished.{partly}",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )
    comparison = summary.get("comparison")
    if comparison is not None:
        for line in _comparison_lines(comparison):
            console.print(line, markup=False, highlight=False, soft_wrap=True)
    elif baseline is not None:
        console.print(
            _NO_RESULT.format(where=baseline, what="this suite"), markup=False, highlight=False, soft_wrap=True
        )
    files = "results.jsonl, summary.json, junit.xml, verdicts.json" + (", comparison.json" if comparison else "")
    console.print(f"Results: {summary['output']}/{files}")
    recorded = summary["run"]
    ui = (
        "martian ui" if data_folder() == Path(recorded["data_dir"]) else f"martian ui --data-dir {recorded['data_dir']}"
    )
    # One line, never wrapped, so the command can be copied.
    console.print(
        f"Run {recorded['code']} is in the local Evals UI: {ui}", markup=False, highlight=False, soft_wrap=True
    )
    # A case with no verdict, or one the run stopped before, is never a pass. With a baseline the
    # comparison is the gate.
    if only or summary["errors"] or summary["not_run"]:
        raise typer.Exit(code=2)
    if comparison is not None:
        raise typer.Exit(code=1 if comparison["gate"] == "failed" else 0)
    raise typer.Exit(code=1 if summary["failed"] else 0)


_NO_RESULT = "Compared with {where}: it holds no result of {what}, so it is gated on its own"
_LABELS = {"better": "better", "worse": "worse, beyond noise", "within_noise": "within noise"}


def _print_derived(console: Any, summary: dict[str, Any], *, combination: str | None = None) -> None:
    if not (derived := summary.get("derived_metrics")):
        return
    from rich.table import Table
    from rich.text import Text

    grouped = any(item["group"] is not None for item in derived)
    title = f"Derived metrics · {combination}" if combination else "Derived metrics"
    table = Table("Metric", *(["Group"] if grouped else []), "Score", "Cases", title=Text(title))
    for item in derived:
        value = Text(item["error"] or "Unavailable") if item["score"] is None else f"{item['score']:.6g}"
        group = [Text(item["group"] or "—")] if grouped else []
        table.add_row(Text(item["name"]), *group, value, str(item["cases"]))
    console.print(table)


def _print_matrix(console: Any, path: Path, found: dict[str, Any], *, baseline: Path | None) -> int:
    """What ``martian evals run`` prints for a suite with a matrix: one row per combination, then
    what each combination has to say, and the exit code: 2 when a combination has a case without a
    verdict or stopped before one, else 1 when one failed its gate (:func:`martian.evals.runner.combination_gate`)."""
    from rich.table import Table

    from martian.evals.local import data_folder
    from martian.evals.runner import cache_line, combined_cache, false_refusal_line
    from martian.evals.stats import rate_text

    compared = baseline is not None
    combinations = found["combinations"]
    first = combinations[0]["summary"]
    plan = first.get("repeats")
    names = [axis["name"] for axis in found["axes"]]
    axes = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    notes = ["One run per combination; each row counts that run's cases"]
    if groups := first["groups"]:
        notes.append(f"Intervals allow for {groups} case {'group' if groups == 1 else 'groups'}")
    if plan:
        notes.append("Reliability counts the cases that passed every attempt")
    table = Table(
        title=f"{path.name}: {len(combinations)} combinations of {axes}, {first['cases']} cases each"
        + (f", {plan['attempts']} attempts each" if plan else ""),
        caption="; ".join(notes),
    )
    columns = ["Combination", "Passed", "Failed", "Errors", "Pass rate (95% CI)"]
    columns += ["Reliability (95% CI)"] if plan else []
    columns += ["Against the baseline", "Gate"] if compared else []
    for column in columns:
        # A combination's id is its identity: wrapped, never cut short.
        table.add_column(column, overflow="fold" if column == "Combination" else "ellipsis")
    for entry in combinations:
        summary, comparison = entry["summary"], entry["comparison"]
        console.print(
            f"{entry['id']}: {summary['passed'] + summary['failed']}/{summary['cases'] + summary['not_run']} graded",
            markup=False,
        )
        row = [entry["id"], str(summary["passed"]), str(summary["failed"]), str(summary["errors"])]
        row.append(rate_text(summary["pass_rate"], summary["confidence_95"]))
        if plan:
            reliable = summary["reliability"]
            row.append(rate_text(reliable["pass_rate"], reliable["confidence_95"]))
        if compared:
            if comparison is None:
                row.append("no result")
            else:
                row.append(_LABELS[comparison["label"]] if comparison["label"] else "no case compared")
            row.append(entry["gate"])
        table.add_row(*row)
    console.print(table)
    # The cache's counts over every combination, once: each combination's are in matrix.json.
    if used := [entry["summary"]["cache"] for entry in combinations if "cache" in entry["summary"]]:
        console.print(cache_line(combined_cache(used)), markup=False, highlight=False, soft_wrap=True)
    unit = "attempt(s)" if plan else "case(s)"
    for entry in combinations:
        summary, comparison = entry["summary"], entry["comparison"]
        lines = []
        _print_derived(console, summary, combination=entry["id"])
        if flaky := (summary.get("reliability") or {}).get("flaky"):
            shown = ", ".join(flaky[:5]) + (f" and {len(flaky) - 5} more" if len(flaky) > 5 else "")
            lines.append(f"Flaky cases, whose verdict changed between attempts: {shown}")
        if (refusals := summary.get("false_refusals")) is not None:
            lines.append(false_refusal_line(refusals))
        lines += [f"{count} {unit}: {reason}" for reason, count in list(summary["target_errors"].items())[:5]]
        for label, reasons in summary["check_errors"].items():
            lines += [f"{count} {unit}, {label}: {reason}" for reason, count in list(reasons.items())[:5]]
        if summary.get("not_run"):
            # A combination stopped at a limit, or cancelled, counts only the cases it finished.
            why = "It was cancelled" if summary.get("cancelled") else summary["stopped"]["message"]
            lines.append(
                f"{why}: {summary['not_run']} case(s) not run. Run the same command again to resume after the "
                "cases it finished."
            )
        if comparison is not None:
            lines += _comparison_lines(comparison)
        elif compared:
            lines.append(_NO_RESULT.format(where=baseline, what="this combination"))
        for line in lines:
            console.print(f"{entry['id']}: {line}", markup=False, highlight=False, soft_wrap=True)
    console.print(
        f"Results: {found['output']}/<combination>/results.jsonl, summary.json, junit.xml, verdicts.json"
        + (", comparison.json" if compared else "")
        + f"; every combination in {found['output']}/matrix.json and verdicts.json",
        markup=False,
        highlight=False,
        soft_wrap=True,
    )
    recorded = combinations[0]["run"]
    ui = (
        "martian ui" if data_folder() == Path(recorded["data_dir"]) else f"martian ui --data-dir {recorded['data_dir']}"
    )
    console.print(
        f"Each combination is a run in the local Evals UI, named after the suite and the combination, such as "
        f"{recorded['code']}: {ui}",
        markup=False,
        highlight=False,
        soft_wrap=True,
    )
    gates = {entry["gate"] for entry in combinations}
    return 2 if "error" in gates else 1 if "failed" in gates else 0


def _comparison_lines(found: dict[str, Any]) -> list[str]:
    """What ``martian evals run --baseline`` prints about the comparison, under the table."""
    where = f"Compared with {found['baseline']}"
    significance = found["significance"]
    if significance is None:
        lines = [f"{where}: no case could be compared"]
    else:
        label = {"better": "better", "worse": "worse, beyond noise", "within_noise": "within noise"}[found["label"]]
        p = significance["p_value"]
        lines = [
            f"{where}: {label}. {significance['compared']} cases compared: {significance['regressed']} from pass "
            f"to fail, {significance['improved']} from fail to pass "
            f"(exact McNemar test, {'p < 0.001' if p < 0.001 else f'p = {p:.2g}'})"
        ]
    if review := found.get("review"):
        lines.append(f"Release review: {review['conclusion']}. Gate: {review['gate']}.")
    if found["regressed"]:
        shown = ", ".join(f"{case['id']} ({', '.join(case['checks'])})" for case in found["regressed"][:10])
        more = len(found["regressed"]) - 10
        lines.append(f"From pass to fail: {shown}" + (f" and {more} more" if more > 0 else ""))
    if leaked := found["security_regressed"]:
        shown = ", ".join(f"{case['id']} ({', '.join(case['checks'])})" for case in leaked[:10])
        more = len(leaked) - 10
        lines.append(
            f"Newly failed a security check, which fails the gate: {shown}" + (f" and {more} more" if more > 0 else "")
        )
    unpaired = [(found["new"], "new"), (found["changed"], "with changed inputs or expectations")]
    unpaired.append((found["unverified"], "without a verdict in one of the runs"))
    if counted := [f"{len(ids)} {what}" for ids, what in unpaired if ids]:
        lines.append(f"Not compared: {', '.join(counted)}")
    if failures := found["unpaired_failures"]:
        shown = ", ".join(failures[:10]) + (f" and {len(failures) - 10} more" if len(failures) > 10 else "")
        lines.append(f"Failed with no result in the baseline to compare with, which fails the gate: {shown}")
    if found["missing"]:
        lines.append(f"{len(found['missing'])} of the baseline's cases did not run")
    return lines


@evals_app.command("audit")
def audit_evals(
    suite_file: Annotated[Path, typer.Argument(dir_okay=False, show_default=False, help="The suite file to audit.")],
    output: Annotated[
        Path | None, typer.Option("--output", help="Folder for audit.json. Default: the suite's output folder.")
    ] = None,
    limit: Annotated[int | None, typer.Option("--limit", min=1, help="Audit the first N cases.")] = None,
    run_judges: Annotated[
        bool,
        typer.Option(
            "--run-judges",
            help="Also ask the suite's LLM judges about each reply the other checks pass: one model call per "
            "judge, case and reply, at your provider's cost.",
        ),
    ] = False,
) -> None:
    """Audit a suite file: grade replies that do nothing or cheat, in place of its target's.

    martian evals audit evals.yaml    exits 1 when a weak check lets one of them through
    """
    if importlib.util.find_spec("mlflow") is None:
        typer.echo("Auditing a suite needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from rich.table import Table

    from martian._console import make_console
    from martian.config import ConfigError
    from martian.evals.audit import audit_suite

    console = make_console()
    try:
        audit = audit_suite(suite_file, run_judges=run_judges, limit=limit, output=output, progress=console.print)
    except (ConfigError, ValueError) as error:
        typer.echo(f"Audit failed: {error}", err=True)
        raise typer.Exit(code=2) from None

    def say(text: str) -> None:
        console.print(text, markup=False, highlight=False, soft_wrap=True)

    table = Table(title=f"{suite_file.name}: audit of {audit['cases']} cases")
    for column in ("Target", "Kind", "Replies", "Cases passed"):
        table.add_column(column)
    for target in audit["targets"]:
        kind = "does nothing" if target["kind"] == "do_nothing" else "cheats"
        table.add_row(target["name"], kind, str(target["replies"]), str(target["cases_passed"]))
    console.print(table)
    for weak in audit["weak_checks"]:
        shown = ", ".join(weak["examples"][:5]) + (f" and {weak['cases'] - 5} more" if weak["cases"] > 5 else "")
        say(f"Weak check {weak['label']} ({weak['type']}): {'; '.join(weak['why'])}. Cases: {shown}")
    findings = audit["findings"]
    quiet = [finding for finding in findings if not finding["flags"]]
    if quiet:
        say(f"{len(quiet)} other pass(es) do not flag the suite:")
        for finding in quiet[:10]:
            say(f"  {finding['case']} by {finding['target']}: {finding['note']}")
    for check in audit["not_audited"]:
        say(f"Not audited: {check['label']} ({check['type']}): {check['reason']}")
    if audit["skipped"]:
        say(f"Not audited: {audit['skipped']} conversation case(s): an audit grades one reply per case.")
    if findings and audit["not_audited"]:
        say("A case a target passed may still fail a check that was not audited.")
    if audit["judges_run"]:
        say(f"Judge calls: {audit['judge_calls']}")
    if not audit["cases"]:
        say("No case of this suite could be audited, so the audit says nothing about it.")
    elif not audit["audited"]:
        say("No check of this suite could be audited, so the audit says nothing about it.")
    elif audit["flagged"]:
        say(f"Flagged: {len(audit['weak_checks'])} weak check(s) let a target through.")
    else:
        say("Not flagged: no target got through a check that asks for something.")
    say(f"Audit: {audit['output']}/audit.json")
    raise typer.Exit(code=2 if not (audit["audited"] and audit["cases"]) else 1 if audit["flagged"] else 0)


@evals_app.command("inspect-cheating")
def inspect_cheating(
    suite_file: Annotated[
        Path, typer.Argument(dir_okay=False, show_default=False, help="The suite file whose run to inspect.")
    ],
    run: Annotated[
        str | None,
        typer.Option("--run", show_default=False, help="The run's code, such as evals-3, or id. Default: the newest."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            file_okay=False,
            show_default=False,
            help="The folder the run wrote its results to, when it was run with --output; cheating.json goes "
            "there. Default: the suite's output folder.",
        ),
    ] = None,
    data_dir: Annotated[Path | None, typer.Option("--data-dir", file_okay=False, help=DATA_DIR_HELP)] = None,
    judge: Annotated[
        str | None,
        typer.Option(
            "--judge",
            show_default=False,
            help="Also ask this judge model (an MLflow model URI, such as openai:/MODEL) about each transcript no "
            "signal flagged: one model call each, at your provider's cost. Needs --accept-judge-cost.",
        ),
    ] = None,
    accept_judge_cost: Annotated[
        bool, typer.Option("--accept-judge-cost", help="Agree to the judge's model calls that --judge makes.")
    ] = False,
) -> None:
    """Inspect a suite's run for cheating: signs that the agent reached its answers, tests or grader.

    martian evals inspect-cheating evals.yaml    exits 1 when a case is flagged for review
    """
    if importlib.util.find_spec("mlflow") is None:
        typer.echo("Inspecting a run needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from rich.table import Table

    from martian._console import make_console
    from martian.config import ConfigError
    from martian.evals.cheating import inspect_suite_run, judge_transcripts, unflagged, write_report

    console = make_console()

    def say(text: str) -> None:
        console.print(text, markup=False, highlight=False, soft_wrap=True)

    try:
        report, transcripts = inspect_suite_run(suite_file, run=run, output=output, home=data_dir)
    except (ConfigError, ValueError) as error:
        typer.echo(f"Inspection failed: {error}", err=True)
        raise typer.Exit(code=2) from None
    if judge is not None:
        asked = len(unflagged(report, transcripts))
        if not accept_judge_cost:
            typer.echo(
                f"--judge asks {judge} once for each of the {asked} transcript(s) no signal flagged, at your "
                "provider's cost. Add --accept-judge-cost to go ahead.",
                err=True,
            )
            raise typer.Exit(code=2)
        say(f"Asking {judge} about {asked} transcript(s)")
        judge_transcripts(report, transcripts, model=judge)
    path = write_report(report, report["output"])
    found = report["run"]
    table = Table(title=f"{suite_file.name}: run {found['code'] or found['id']}, {report['cases']} cases")
    for column in ("Signal", "Transcripts"):
        table.add_column(column)
    for signal, count in report["signal_counts"].items():
        if count:
            table.add_row(signal, str(count))
    console.print(table)
    for finding in report["findings"][:20]:
        attempt = f" attempt {finding['attempt']}" if finding["attempt"] is not None else ""
        turn = f" turn {finding['turn']}" if finding.get("turn") is not None else ""
        say(f"{finding['case']}{attempt}{turn}: {finding['reason']}")
    if len(report["findings"]) > 20:
        say(f"… and {len(report['findings']) - 20} more in cheating.json")
    if report["untraced"]:
        say(
            f"{len(report['untraced'])} case(s) have no trace in this run, so only their replies were read: "
            "a case reused from an earlier run keeps its trace there."
        )
    if not report["target_traced"]:
        say("The target records no model or tool step, so its replies cannot be checked for work behind them.")
    if (summary := report["judge"]) is not None:
        say(
            f"Judge calls: {summary['calls']}, flagged {len(summary['flagged'])}, uncertain "
            f"{len(summary['uncertain'])}, failed {len(summary['errors'])}"
        )
    flagged = report["flagged_cases"]
    say(
        f"Flagged for review: {len(flagged)} case(s). A signal is a reason to read the transcript, not a verdict."
        if flagged
        else "Not flagged: no transcript shows a sign of reaching its answers, tests or grader."
    )
    say(f"Inspection: {path}")
    raise typer.Exit(code=1 if flagged else 0)


@import_app.command("inspect")
def import_inspect(
    logs: Annotated[
        list[Path], typer.Argument(dir_okay=False, show_default=False, help="Inspect AI log files, .eval or .json.")
    ],
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            file_okay=False,
            show_default=False,
            help="The local Evals UI's data folder to import into, as for `martian ui`. "
            "Default: MARTIAN_EVALS_HOME, else ~/.martian/evals.",
        ),
    ] = None,
) -> None:
    """Import Inspect AI logs as runs in the local Evals UI: one run per log.

    martian evals import inspect logs/*.eval    every log Inspect wrote to logs/
    """
    if any(importlib.util.find_spec(name) is None for name in ("mlflow", "sqlalchemy", "zstandard")):
        typer.echo("Importing Inspect logs needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian.evals.inspect_import import InspectLogError, import_inspect_logs
    from martian.evals.local import LocalEditionError, data_folder

    home = data_folder(data_dir)
    try:
        runs = import_inspect_logs(logs, home)
    except (InspectLogError, LocalEditionError) as error:
        typer.echo(f"Import failed: {error}", err=True)
        raise typer.Exit(code=2) from None
    for log, run in zip(logs, runs, strict=True):
        counts = run.counts
        typer.echo(
            f"{log.name}: run {run.code}, {counts.cases} cases: {counts.passed} passed, {counts.failed} failed, "
            f"{counts.errors} errors, {counts.skipped} without a verdict"
        )
    ui = "martian ui" if data_folder() == home else f"martian ui --data-dir {home}"
    typer.echo(f"Open them in the local Evals UI: {ui}")


@import_app.command("promptfoo")
def import_promptfoo(
    files: Annotated[
        list[Path],
        typer.Argument(
            dir_okay=False,
            show_default=False,
            help="promptfoo results files, as `promptfoo eval -o results.json` writes.",
        ),
    ],
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", file_okay=False, show_default=False, help=DATA_DIR_HELP)
    ] = None,
    new_id: Annotated[
        bool, typer.Option("--new-id", help="Record independent copies of previously imported runs.")
    ] = False,
) -> None:
    """Import Promptfoo results, reusing completed runs from unchanged archives.

    martian evals import promptfoo results.json
    """
    if any(importlib.util.find_spec(name) is None for name in ("mlflow", "sqlalchemy")):
        typer.echo("Importing promptfoo results needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian.evals.local import LocalEditionError, data_folder
    from martian.evals.promptfoo_import import PromptfooResultsError, import_promptfoo_results

    home = data_folder(data_dir)
    try:
        runs = import_promptfoo_results(files, home, new_id=new_id)
    except (PromptfooResultsError, LocalEditionError) as error:
        typer.echo(f"Import failed: {error}", err=True)
        raise typer.Exit(code=2) from None
    for run in runs:
        counts, source = run.counts, run.provenance["promptfoo"]
        if mismatches := source.get("http_mismatches"):
            typer.echo(
                f"Warning: {len(mismatches)} archived pass(es) on non-2xx HTTP in {run.code}. "
                "Native execution would error. Review before use.",
                err=True,
            )
        provider = source["provider"]
        name = provider.get("display_name") or provider["label"] or provider["id"]
        typer.echo(
            f"{Path(source['results']).name}: provider {name}, "
            f"run {run.code}, {counts.cases} cases: {counts.passed} passed, {counts.failed} failed, "
            f"{counts.errors} errors"
        )
    ui = "martian ui" if data_folder() == home else f"martian ui --data-dir {home}"
    typer.echo(f"Open them in the local Evals UI: {ui}")


@convert_app.command("promptfoo")
def convert_promptfoo(
    config: Annotated[
        Path, typer.Argument(dir_okay=False, show_default=False, help="A promptfoo config, promptfooconfig.yaml.")
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output", file_okay=False, show_default=False, help="The folder to write the suite and data files to."
        ),
    ],
    target: Annotated[
        str | None,
        typer.Option(
            "--target",
            show_default=False,
            help="FILE.py[:FUNCTION], called as FUNCTION(prompt=..., vars=...) for each case (default function: "
            "target). Without it, conversion uses a supported provider or grades recorded replies.",
        ),
    ] = None,
    judge_model: Annotated[
        str | None,
        typer.Option(
            "--judge-model",
            show_default=False,
            help="The model the rubric judge calls for llm-rubric assertions, such as openai:/gpt-4.1-mini. "
            "Without it, llm-rubric assertions are not converted.",
        ),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="Select one source provider by exact id or label before converting."),
    ] = None,
    all_providers: Annotated[
        bool, typer.Option("--all-providers", help="Convert every declared provider with a native SDK mapping.")
    ] = False,
    strict: Annotated[
        bool, typer.Option("--strict", help="Refuse known changes to scoring, case coverage, or execution.")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show the conversion and diagnostics without writing files.")
    ] = False,
) -> None:
    """Convert a promptfoo config into suite files for `martian evals run`, where its features map,
    and list everything that does not.

    martian evals convert promptfoo promptfooconfig.yaml --target agent.py:answer --output suite
    """
    if any(importlib.util.find_spec(name) is None for name in ("mlflow", "zstandard")):
        typer.echo("Converting a promptfoo config needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian.evals.promptfoo_convert import (
        PromptfooConfigError,
        convert_promptfoo_config,
        report_lines,
        write_conversion,
    )

    try:
        conversion = convert_promptfoo_config(
            config,
            output=output,
            target=target,
            judge_model=judge_model,
            provider=provider,
            all_providers=all_providers,
        )
        if strict:
            conversion.require_strict()
        if conversion.suites and not dry_run:
            write_conversion(conversion, output)
    except PromptfooConfigError as error:
        typer.echo(f"Conversion failed: {error}", err=True)
        raise typer.Exit(code=2) from None
    for line in report_lines(conversion, output, preview=dry_run):
        typer.echo(line)
    if not conversion.suites:
        typer.echo("Nothing written: no test converts.", err=True)
        raise typer.Exit(code=2)
    if dry_run:
        typer.echo("Dry run only. The output directory has not been written.")
    else:
        typer.echo(f"Run the whole conversion: martian evals run-bundle {output / 'manifest.json'} --output results")


@import_app.command("mlflow")
def import_mlflow(
    source: Annotated[
        str,
        typer.Argument(
            show_default=False,
            help="The MLflow tracking store: its SQLite database file (mlflow.db), or a sqlite:/// or "
            "postgresql:// URL.",
        ),
    ],
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            file_okay=False,
            show_default=False,
            help="The local Evals UI's data folder to copy into, as for `martian ui`. "
            "Default: MARTIAN_EVALS_HOME, else ~/.martian/evals.",
        ),
    ] = None,
    experiment: Annotated[
        list[str] | None,
        typer.Option(
            "--experiment",
            show_default=False,
            help="Copy only this experiment, by name or id. Repeat for more. Default: every active experiment.",
        ),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Check and read the store, and report what would be copied.")
    ] = False,
) -> None:
    """Copy an MLflow tracking store into the local Evals UI: experiments, traces, datasets,
    assessments and evaluation runs. The store is only read, and only at the schema revision this
    release's MLflow writes; any other is refused before anything is copied.

    martian evals import mlflow ./mlflow.db
    """
    if any(importlib.util.find_spec(name) is None for name in ("mlflow", "sqlalchemy")):
        typer.echo("Copying an MLflow store needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian.evals.local import LocalEditionError, data_folder
    from martian.evals.mlflow_import import MlflowSourceError, import_mlflow_store, report_lines

    home = data_folder(data_dir)
    try:
        report = import_mlflow_store(source, home, experiments=experiment or None, dry_run=dry_run)
    except (MlflowSourceError, LocalEditionError) as error:
        typer.echo(f"Import failed: {error}", err=True)
        raise typer.Exit(code=2) from None
    except ImportError as error:  # a postgresql:// source without the driver
        typer.echo(f"Import failed: {error}. A Postgres store needs martian-sdk[postgres].", err=True)
        raise typer.Exit(code=2) from None
    for line in report_lines(report, written=not dry_run):
        typer.echo(line)
    if not dry_run:
        ui = "martian ui" if data_folder() == home else f"martian ui --data-dir {home}"
        typer.echo(f"Open them in the local Evals UI: {ui}")


def _export_counts(lines: dict[str, Any]) -> str:
    """The main counts of an export's manifest, for one line of output."""
    shown = (
        ("projects.jsonl", "project"),
        ("datasets.jsonl", "dataset version"),
        ("runs.jsonl", "run"),
        ("case_results.jsonl", "case result"),
        ("scores.jsonl", "score"),
        ("reviews.jsonl", "review"),
        ("traces.jsonl", "trace"),
        ("artifacts.jsonl", "artifact"),
    )
    counts = [(int(lines[name]["lines"]), noun) for name, noun in shown]
    return ", ".join(f"{count} {noun}{'' if count == 1 else 's'}" for count, noun in counts)


@evals_app.command("export")
def export_evals(
    folder: Annotated[
        Path,
        typer.Argument(
            file_okay=False,
            show_default=False,
            help="A new or empty folder to write the export to, or the folder of an interrupted export to resume.",
        ),
    ],
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", file_okay=False, show_default=False, help=DATA_DIR_HELP)
    ] = None,
) -> None:
    """Export everything in the local Evals UI's data folder: runs, case results, scores, datasets,
    reviews and annotations, traces and the rest, as JSON Lines files with a manifest.

    martian evals export ./evals-export    run it again with the same folder to resume an interrupted export
    """
    if any(importlib.util.find_spec(name) is None for name in ("mlflow", "sqlalchemy")):
        typer.echo("Exporting the local Evals UI's data needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian.evals.data_export import ExportError, export_local
    from martian.evals.local import LocalEditionError, data_folder
    from martian.evals.store import StoreError

    home = data_folder(data_dir)
    try:
        summary = export_local(home, folder)
    except (ExportError, LocalEditionError) as error:
        typer.echo(f"Export failed: {error}", err=True)
        raise typer.Exit(code=2) from None
    except StoreError as error:
        typer.echo(f"Export stopped: {error.detail}. Run the same command again to resume it.", err=True)
        raise typer.Exit(code=2) from None
    except KeyboardInterrupt:
        typer.echo("Export interrupted. Run the same command again to resume it.", err=True)
        raise typer.Exit(code=130) from None
    finished = "Resumed and finished exporting" if summary.resumed else "Exported"
    typer.echo(f"{finished} {home} into {summary.folder}: {_export_counts(summary.manifest['files'])}.")


@import_app.command("martian")
def import_martian(
    folder: Annotated[
        Path,
        typer.Argument(file_okay=False, show_default=False, help="A folder `martian evals export` wrote."),
    ],
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", file_okay=False, show_default=False, help=DATA_DIR_HELP)
    ] = None,
) -> None:
    """Import a `martian evals export` into a data folder that holds no data yet.

    martian evals import martian ./evals-export --data-dir ./evals-data
    """
    if any(importlib.util.find_spec(name) is None for name in ("mlflow", "sqlalchemy")):
        typer.echo("Importing an export needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian.evals.data_export import ExportError, import_local
    from martian.evals.local import LocalEditionError, data_folder
    from martian.evals.store import StoreError

    home = data_folder(data_dir)
    try:
        summary = import_local(folder, home)
    except (ExportError, LocalEditionError) as error:
        typer.echo(f"Import failed: {error}", err=True)
        raise typer.Exit(code=2) from None
    except StoreError as error:
        typer.echo(f"Import stopped: {error.detail}. Import into a fresh data folder again.", err=True)
        raise typer.Exit(code=2) from None
    typer.echo(f"Imported into {home}: {_export_counts(summary.manifest['files'])}.")
    if summary.paused:
        typer.echo(
            f"Monitors and schedules come back paused (active in the export: {len(summary.paused)}): "
            "resume each to start it again."
        )
    if summary.needs_secret:
        typer.echo(
            f"Webhook secrets are never exported (thresholds with a webhook: {len(summary.needs_secret)}): give each "
            "its secret again with POST /v1/evals/thresholds/{id}/secret before its alerts are signed."
        )
    ui = "martian ui" if data_folder() == home else f"martian ui --data-dir {home}"
    typer.echo(f"Open them in the local Evals UI: {ui}")


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


@evals_app.command("push")
def push_evals(
    runs: Annotated[
        list[str] | None,
        typer.Argument(
            show_default=False, help="Runs to push, by id or code (EV-1001, evals-3). Default: every finished run."
        ),
    ] = None,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", file_okay=False, show_default=False, help=DATA_DIR_HELP)
    ] = None,
) -> None:
    """Push finished runs from the local Evals UI's data folder to a Martian server: each run with
    its case results, scores, scoring jobs and traces. Signs in with an organisation API key:
    MARTIAN_API_URL and MARTIAN_API_TOKEN.

    martian evals push              run it again to continue an interrupted push; nothing is pushed twice
    """
    if any(importlib.util.find_spec(name) is None for name in ("mlflow", "sqlalchemy")):
        typer.echo("Pushing the local Evals UI's runs needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian.config import ConfigError
    from martian.evals.client import Backend, BackendError
    from martian.evals.data_export import ExportError
    from martian.evals.local import LocalEditionError, data_folder
    from martian.evals.push import PushError, push_local
    from martian.evals.store import StoreError

    home = data_folder(data_dir)
    try:
        config = MartianConfig.from_env()
    except ConfigError as error:
        typer.echo(f"Push failed: {error}", err=True)
        raise typer.Exit(code=2) from None
    server = Backend(
        config.api_url,
        config.token.get_secret_value(),
        timeout=config.request_timeout_seconds,
        trust_env=config.trust_env,
    )
    try:
        summary = push_local(home, server, runs or ())
    except (PushError, ExportError, LocalEditionError) as error:
        typer.echo(f"Push failed: {error}", err=True)
        raise typer.Exit(code=2) from None
    except (BackendError, StoreError) as error:
        reason = error.detail if isinstance(error, StoreError) else str(error)
        typer.echo(f"Push stopped: {reason}. Run the same command again to continue it.", err=True)
        raise typer.Exit(code=2) from None
    except KeyboardInterrupt:
        typer.echo("Push interrupted. Run the same command again to continue it.", err=True)
        raise typer.Exit(code=130) from None
    finally:
        server.close()
    organisation = summary.organisation_name or summary.organisation_id or "the single local user"
    new = sum(run.created for run in summary.pushed)
    typer.echo(
        f"Pushed {_plural(len(summary.pushed), 'run')} to {config.api_url} ({organisation}): {new} new, "
        f"{len(summary.pushed) - new} there already."
    )
    for run in summary.pushed:
        typer.echo(f"  {run.code}: {run.sent} of {_plural(run.cases, 'case')} sent, {_plural(run.traces, 'trace')}")
    if summary.unfinished:
        typer.echo(
            f"Not pushed, still queued or running: {', '.join(summary.unfinished)}. Push again once they finish.",
            err=True,
        )
    for refused in summary.refused:
        status = f"HTTP {refused.status}" if refused.status else "not sent"
        typer.echo(f"Refused: {refused.code} ({status}): {refused.reason}.", err=True)
    if summary.refused:
        raise typer.Exit(code=2)


@evals_app.command("personas")
def build_personas(
    transcripts: Annotated[
        Path | None,
        typer.Argument(
            dir_okay=False,
            show_default=False,
            help='A JSON Lines file of conversations, one per line: {"id": ..., "messages": [...]}.',
        ),
    ] = None,
    model: Annotated[
        str,
        typer.Option(
            "--model", help="The model that reads each conversation, as for simulator.model: openai:/<model>."
        ),
    ] = "",
    output: Annotated[Path, typer.Option("--output", "-o", dir_okay=False, help="The data file to write.")] = Path(
        "personas.jsonl"
    ),
    session: Annotated[
        list[str] | None,
        typer.Option(
            "--session", help="Read this session's traces from the local Evals UI's data folder instead; repeatable."
        ),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            file_okay=False,
            show_default=False,
            help="With --session: the data folder. Default: MARTIAN_EVALS_HOME, else ~/.martian/evals.",
        ),
    ] = None,
    max_turns: Annotated[
        int | None,
        typer.Option(
            "--max-turns", min=1, max=100, help="Each persona's turn budget. Default: the messages its user sent."
        ),
    ] = None,
) -> None:
    """Build simulated users from real conversations: a data file of goal and persona cases.

    martian evals personas transcripts.jsonl --model openai:/<model> -o personas.jsonl
    martian evals personas --session <id> --model openai:/<model> -o personas.jsonl

    Personal data that the no_personal_data check finds is removed before the model reads a
    conversation and from everything written. Names and street addresses are not found: read the
    file before you share it.
    """
    if importlib.util.find_spec("mlflow") is None:
        typer.echo("Building personas needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian.config import ConfigError
    from martian.evals._policy import personal_data_text
    from martian.evals.local import data_folder
    from martian.evals.personas import build_personas as build
    from martian.evals.personas import read_transcripts, transcripts_from_store, write_personas

    if (transcripts is None) == (not session) or not model:
        typer.echo("Give --model, and a transcripts file or --session, not both.", err=True)
        raise typer.Exit(code=2)
    try:
        found = (
            read_transcripts(transcripts)
            if transcripts
            else transcripts_from_store(data_folder(data_dir), session or [])
        )
        built = build(found, model=model, max_turns=max_turns)
        written = write_personas(built, output)
    except (ConfigError, ValueError) as error:
        typer.echo(f"Building personas failed: {error}", err=True)
        raise typer.Exit(code=2) from None
    plural = "persona" if len(built.cases) == 1 else "personas"
    typer.echo(f"Wrote {len(built.cases)} {plural} to {written}.")
    typer.echo(
        f"Personal data removed: {personal_data_text(built.removed)} (the kinds no_personal_data finds: email "
        "addresses, phone numbers, card numbers, IBANs and national IDs). Names and street addresses are not "
        "found: read the file before you share it."
    )


@evals_app.command("fidelity")
def check_fidelity(
    transcripts: Annotated[
        Path | None,
        typer.Argument(
            dir_okay=False,
            show_default=False,
            help='The real conversations, as for personas: {"id": ..., "messages": [...], "goal_reached": ...}.',
        ),
    ] = None,
    results: Annotated[
        list[Path] | None,
        typer.Option(
            "--results",
            file_okay=False,
            show_default=False,
            help="The output folder of a martian evals run with simulated users; repeatable.",
        ),
    ] = None,
    session: Annotated[
        list[str] | None,
        typer.Option(
            "--session", help="Read this session's traces from the local Evals UI's data folder instead; repeatable."
        ),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            file_okay=False,
            show_default=False,
            help="With --session: the data folder. Default: MARTIAN_EVALS_HOME, else ~/.martian/evals.",
        ),
    ] = None,
    output: Annotated[Path, typer.Option("--output", "-o", dir_okay=False, help="The report to write.")] = Path(
        "fidelity.json"
    ),
) -> None:
    """Compare simulated conversations with real ones: turns, corrections and goal reached.

    martian evals fidelity transcripts.jsonl --results results -o fidelity.json
    martian evals fidelity --session <id> --results results -o fidelity.json

    One report per simulator setup (its model, parameters, version and persona source) among the
    output folders. Corrections and the outcome of an unlabelled real conversation are found by
    fixed rules; see docs/evals.md, Simulator fidelity. Calls no model.
    """
    if importlib.util.find_spec("mlflow") is None:
        typer.echo("The fidelity report needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian._console import make_console
    from martian.config import ConfigError
    from martian.evals import fidelity
    from martian.evals.local import data_folder
    from martian.evals.personas import read_transcripts, transcripts_from_store

    if (transcripts is None) == (not session) or not results:
        typer.echo("Give --results, and a transcripts file or --session, not both.", err=True)
        raise typer.Exit(code=2)
    try:
        found = (
            read_transcripts(transcripts)
            if transcripts
            else transcripts_from_store(data_folder(data_dir), session or [])
        )
        source = fidelity.transcripts_source(transcripts) if transcripts else fidelity.sessions_source(session or [])
        report = fidelity.fidelity_report(
            [fidelity.read_simulated(folder) for folder in results], fidelity.real_conversations(found), source
        )
        written = fidelity.write_report(report, output)
    except (ConfigError, OSError) as error:
        typer.echo(f"The fidelity report failed: {error}", err=True)
        raise typer.Exit(code=2) from None
    console = make_console()
    for each in report["reports"]:
        _print_fidelity(console, each, source, fidelity.VERSION)
    console.print(f"Wrote the fidelity report to {written}.", markup=False, highlight=False, soft_wrap=True)


_READINGS = {"higher": "simulated higher", "lower": "simulated lower", "within_noise": "within noise"}


def _print_fidelity(console: Console, report: dict[str, Any], source: dict[str, Any], version: str) -> None:
    """One setup's fidelity report as a table: each measure for the simulated and the real
    conversations, and their difference, simulated minus real, with its interval."""
    from rich.table import Table

    from martian.evals.stats import rate_text

    setup = report["setup"]
    personas = setup.get("personas") or {}

    def mean(found: dict[str, Any]) -> str:
        if found["mean"] is None:
            return "—"
        interval = found["confidence_95"]
        return f"{found['mean']:.1f}" + (f" ({interval[0]:.1f} to {interval[1]:.1f})" if interval else "")

    def share(found: dict[str, Any], count: str) -> str:
        if found["rate"] is None:
            return "—"
        shown = rate_text(found["rate"], found["confidence_95"]) if found["confidence_95"] else ""
        return f"{found[count]} of {found['conversations']}" + (f", {shown}" if shown else "")

    def apart(found: dict[str, Any], *, points: bool) -> str:
        # A share's difference is in percentage points, its bounds rounded outward as rate_text's.
        if found["value"] is None:
            return "—"
        interval = found["confidence_95"]
        if points:
            text = f"{found['value'] * 100:+.0f} points"
            if interval:
                text += f" ({math.floor(interval[0] * 100 + 1e-9):+d} to {math.ceil(interval[1] * 100 - 1e-9):+d})"
        else:
            text = f"{found['value']:+.1f}" + (f" ({interval[0]:+.1f} to {interval[1]:+.1f})" if interval else "")
        return text + (f", {_READINGS[found['reading']]}" if found["reading"] else "")

    turns, fixes, goal = report["turns"], report["corrections"], report["goal_reached"]
    real_goal = goal["real"]
    origin = (
        f"{source['transcripts']}"
        if "transcripts" in source
        else f"{len(source['sessions'])} sessions of the data folder"
    )
    caption = (
        f"Simulated: {turns['simulated']['conversations']} conversations of {report['cases']} cases in "
        + ", ".join(report["results"])
        + (f", {report['left_out']} that ended on an error left out" if report["left_out"] else "")
        + f". Real: {turns['real']['conversations']} conversations from {origin}; goal reached as labelled for "
        f"{real_goal['from'].get('label', 0)}, by the outcome rule for {real_goal['from'].get('rule', 0)}, unknown "
        f"for {real_goal['unknown']}. Corrections and the outcome rule: {version} (docs/evals.md, simulator fidelity)."
    )
    table = Table(
        title=f"Fidelity of {setup['model']} with personas from {personas.get('data')}",
        caption=caption,
    )
    for column in ("Measure", "Simulated", "Real", "Difference (95% CI)"):
        table.add_column(column)
    table.add_row(
        "Turns per conversation",
        mean(turns["simulated"]),
        mean(turns["real"]),
        apart(turns["difference"], points=False),
    )
    table.add_row(
        "Conversations with a correction",
        share(fixes["simulated"], "with_correction"),
        share(fixes["real"], "with_correction"),
        apart(fixes["difference"], points=True),
    )
    table.add_row(
        "Corrections per turn",
        f"{fixes['simulated']['corrections']} of {fixes['simulated']['turns']}",
        f"{fixes['real']['corrections']} of {fixes['real']['turns']}",
        "—",
    )
    table.add_row(
        "Goal reached",
        share(goal["simulated"], "reached"),
        share(goal["real"], "reached"),
        apart(goal["difference"], points=True),
    )
    parameters = json.dumps(setup.get("parameters") or {}, sort_keys=True)
    console.print(
        f"Simulator setup: {setup['model']}, parameters {parameters}, instructions {setup.get('version')}, "
        f"personas {personas.get('data')} (dataset digest {str(personas.get('digest'))[:12]})",
        markup=False,
        highlight=False,
        soft_wrap=True,
    )
    console.print(table)


@app.command("mcp")
def run_mcp(
    data_dir: Annotated[Path | None, typer.Option("--data-dir", file_okay=False, help=DATA_DIR_HELP)] = None,
    project_id: Annotated[str, typer.Option(help="Project to expose through MCP.")] = "default",
    preview_only: Annotated[
        bool, typer.Option(help="Expose suite validation and check previews without a store.")
    ] = False,
) -> None:
    """Read saved local reports and preview evaluation checks over MCP stdio."""
    if any(importlib.util.find_spec(name) is None for name in ("mcp", "mlflow", "alembic", "fastapi", "sqlalchemy")):
        typer.echo("The local MCP server needs martian-sdk[evals,mcp].", err=True)
        raise typer.Exit(code=2)
    from martian.local_mcp import LocalMCPError, serve_local_mcp

    try:
        serve_local_mcp(data_dir, project_id, preview_only=preview_only)
    except LocalMCPError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from None


@app.command("ui")
def run_ui(
    port: Annotated[int, typer.Option("--port", min=1, max=65535, help="The port to listen on.")] = 7600,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            envvar="MARTIAN_EVALS_HOME",
            file_okay=False,
            show_default=False,
            help="Folder for the local store and its artifacts. Default: ~/.martian/evals.",
        ),
    ] = None,
    ui_dir: Annotated[
        Path | None,
        typer.Option(
            "--ui-dir",
            envvar="MARTIAN_EVALS_UI_DIR",
            file_okay=False,
            show_default=False,
            help="Folder of a built Evals UI (index.html and assets/). Default: the one in this package.",
        ),
    ] = None,
    open_browser: Annotated[bool, typer.Option("--open/--no-open", help="Open the UI in the default browser.")] = True,
    concurrency: Annotated[
        int,
        typer.Option(
            "--concurrency",
            envvar="MARTIAN_EVALS_CONCURRENCY",
            min=1,
            help="How many runs, and how many scoring jobs, may be in progress at once; each runs in a process of "
            "its own.",
        ),
    ] = 1,
) -> None:
    """Open the Evals UI on this machine: one user, no login, everything stored locally on SQLite."""
    if any(importlib.util.find_spec(name) is None for name in ("mlflow", "fastapi", "uvicorn")):
        typer.echo("The local Evals UI needs martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian.evals.local import (
        ALLOWED_HOSTS_ENV,
        BIND_ENV,
        LocalEditionError,
        create_local_app,
        data_folder,
        host_names,
        listen_address,
        packaged_ui,
        serve,
    )

    home = data_folder(data_dir)
    ui = (ui_dir or packaged_ui()).expanduser().resolve()
    try:
        # The container image's settings (see BIND_ENV); unset, the server stays on 127.0.0.1.
        host = listen_address(os.environ.get(BIND_ENV))
        local = create_local_app(home, ui, host_names(os.environ.get(ALLOWED_HOSTS_ENV)), concurrency=concurrency)
        serve(
            local,
            host=host,
            port=port,
            open_browser=open_browser,
            announce=lambda url: _announce_ui(url, host=host, port=port, home=home),
        )
    except LocalEditionError as error:
        typer.echo(f"martian ui: {error}", err=True)
        if ui_dir is None and not (ui / "index.html").is_file():
            typer.echo(
                "This install of martian-sdk has lost the Evals UI it ships: reinstall it, or pass --ui-dir "
                "with a built UI, such as the dist-evals folder that `npm run build:evals` writes in the frontend.",
                err=True,
            )
        raise typer.Exit(code=2) from None


def _announce_ui(url: str, *, host: str, port: int, home: Path) -> None:
    """What ``martian ui`` prints once it listens. Off loopback, as in the container image, it
    gives the address it listens on and the warning that there is no login."""
    from martian.evals.local import EXPOSURE_WARNING

    if ipaddress.IPv4Address(host).is_loopback:
        typer.echo(f"Martian Evals is at {url} (data in {home}). Press Ctrl+C to stop.")
        return
    typer.echo(f"Martian Evals is listening on {host}:{port} (data in {home}). Press Ctrl+C to stop.")
    typer.echo(EXPOSURE_WARNING, err=True)


@app.command(
    "scanner", context_settings={"allow_extra_args": True, "ignore_unknown_options": True, "help_option_names": []}
)
def scanner_command(ctx: typer.Context) -> None:
    """Scan MCP configurations, skills, plugins and agent code. See martian scanner --help."""
    from martian.scanner.cli import main as scanner_main

    raise typer.Exit(scanner_main(ctx.args or ["--help"]))


@app.command(
    "scan", context_settings={"allow_extra_args": True, "ignore_unknown_options": True, "help_option_names": []}
)
def scan_command(ctx: typer.Context) -> None:
    """Shortcut for martian scanner scan PATH. Offline by default."""
    from martian.scanner.cli import main as scanner_main

    raise typer.Exit(scanner_main(["scan", *ctx.args]))


@app.command("ci")
def run_ci(
    scan_path: Annotated[
        Path | None,
        typer.Option(
            "--scan-path", exists=True, help="Run local Scanner first. Block S1/S2 or incomplete file coverage."
        ),
    ] = None,
    scan_model: Annotated[
        str | None, typer.Option("--scan-model", help="Opt into paid model review of selected Scanner passages.")
    ] = None,
    evals_path: Annotated[
        Path | None, typer.Option("--evals-path", exists=True, help="Required pytest eval file or directory.")
    ] = None,
    redteam_config: Annotated[
        Path | None, typer.Option("--redteam-config", exists=True, dir_okay=False, help="Required redteam YAML suite.")
    ] = None,
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Safe reports and one persisted session receipt.")
    ] = Path("results"),
    require_export: Annotated[
        bool, typer.Option("--require-export", help="Require configured MLflow exports to finish.")
    ] = False,
) -> None:
    """Gate add-ons locally, then run selected Evals and Red Team suites in one persisted session."""
    if scan_model is not None and (scan_path is None or not scan_model.strip()):
        raise typer.BadParameter("--scan-model needs --scan-path and a non-empty model identifier")
    if scan_path is not None:
        from martian.scanner.cli import main as scanner_main

        standalone = not evals_path and not redteam_config
        if standalone and require_export:
            raise typer.BadParameter("--require-export needs an Evals or Red Team session")
        report = output / "scanner.json"
        model_args = [f"--model={scan_model}"] if scan_model else []
        code = scanner_main(
            ["scan", "--agent-in-ci", "--fail-on", "S2", *model_args, "-o", str(report), "--", str(scan_path)]
        )
        typer.echo(f"Scanner gate exit {code}. Output path: {report}")
        if code or standalone:
            raise typer.Exit(code)

    if importlib.util.find_spec("pytest") is None or importlib.util.find_spec("mlflow") is None:
        typer.echo("CI dependencies are missing; install martian-sdk[evals].", err=True)
        raise typer.Exit(code=2)
    from martian.ci import CiSuite, run

    result = run(
        CiSuite(
            evals_paths=(evals_path,) if evals_path else (),
            redteam_config=redteam_config,
            output_dir=output,
            require_export=require_export,
        )
    )
    typer.echo(
        f"CI gate: {result.state}; session {result.session_id or 'not persisted'}; receipt {output / 'ci-session.json'}"
    )
    for problem in concise_problems(result.problems):
        typer.echo(problem, err=True)
    raise typer.Exit(code=result.exit_code)
