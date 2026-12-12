"""A Promptfoo conversion is a unit of coverage, even when split across suites."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from martian.evals.promptfoo_convert import Conversion

MANIFEST = "manifest.json"


class Part(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    suite: str
    data: str
    provider: str | None
    provider_index: int | None
    prompt_indices: list[int]
    suite_sha256: str
    data_sha256: str
    # The converter's canonical case IDs encode both source test and prompt positions.
    case_ids: list[str] = Field(min_length=1)
    test_indices: list[int]


class Bundle(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Literal[1]
    source_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    expected: int = Field(gt=0)
    omissions: list[str]
    review_required: bool
    parts: list[Part] = Field(min_length=1)


def _prompts(ids: list[str]) -> list[int]:
    """Zero-based prompt position in the source, in case order (single prompts omit the suffix)."""
    return [int(key.partition(", prompt ")[2] or "1") - 1 for key in ids]


def manifest(conversion: Conversion) -> str:
    parts = []
    for s in conversion.suites:
        ids = [json.loads(row)["id"] for row in s.data.rstrip("\n").split("\n")]
        parts.append(
            Part(
                suite=s.suite_file,
                data=s.data_file,
                provider=s.source_provider,
                provider_index=s.provider_index,
                prompt_indices=_prompts(ids),
                suite_sha256=hashlib.sha256(s.suite.encode()).hexdigest(),
                data_sha256=hashlib.sha256(s.data.encode()).hexdigest(),
                case_ids=ids,
                test_indices=list(s.tests),
            )
        )
    return (
        Bundle(
            version=1,
            source_sha256=conversion.source_digest,
            expected=sum(s.cases for s in conversion.suites),
            omissions=[entry.line() for entry in conversion.unconverted + conversion.compatibility],
            review_required=bool(conversion.strict_blockers),
            parts=parts,
        ).model_dump_json(indent=2)
        + "\n"
    )


def _validate(path: Path) -> Bundle:
    from martian.evals.runner import load_suite
    from martian.evals.suite_file import load_suite_file

    bundle = Bundle.model_validate_json(path.read_bytes())
    names: set[Path] = set()
    coverage: set[tuple[int | None, str]] = set()
    count = 0
    for part in bundle.parts:
        for name, checksum, suffix in (
            (part.suite, part.suite_sha256, ".yaml"),
            (part.data, part.data_sha256, ".jsonl"),
        ):
            file = path.parent / name
            if (
                file.resolve() in names
                or name != file.name
                or file.suffix != suffix
                or file.is_symlink()
                or not file.is_file()
            ):
                raise ValueError(f"Missing, duplicate or unsafe bundle part: {name}")
            names.add(file.resolve())
            if hashlib.sha256(file.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Changed bundle part: {name}")
        suite, _ = load_suite(path.parent / part.suite)
        if suite.data != part.data or suite.matrix:
            raise ValueError(f"Unexpected dataset or matrix in {part.suite}")
        _, cases = load_suite_file(path.parent / part.suite)
        if [case.id for case in cases] != part.case_ids:
            raise ValueError(f"Case coverage changed in {part.suite}")
        tests = {int(key.split(",")[0].removeprefix("test ")) - 1 for key in part.case_ids}
        if tests != set(part.test_indices) or _prompts(part.case_ids) != part.prompt_indices:
            raise ValueError("Prompt coverage changed")
        for key in part.case_ids:
            pair = (part.provider_index, key)
            if pair in coverage:
                raise ValueError("Duplicate provider case")
            coverage.add(pair)
        count += len(cases)
    if count != bundle.expected:
        raise ValueError("Incomplete bundle coverage")
    return bundle


def run_bundle(path: Path, output: Path, *, home: Path | None = None) -> dict[str, Any]:
    from martian.evals.runner import combination_gate, run_suite

    bundle = _validate(path)
    output.mkdir(parents=True, exist_ok=False)
    totals = dict.fromkeys(("passed", "failed", "errors", "not_run"), 0)
    runs = []
    for part in bundle.parts:
        result = run_suite(
            path.parent / part.suite, output=output / Path(part.suite).stem, home=home, resume=False, cache=False
        )
        for key in totals:
            totals[key] += result[key]
        runs.append({"suite": part.suite, "code": result["run"]["code"], "gate": combination_gate(result, None)})
        if result.get("cancelled") or result.get("stopped"):
            break
    totals["not_run"] += bundle.expected - sum(totals.values())
    gate = "error" if bundle.review_required or totals["not_run"] != 0 else combination_gate(totals, None)
    report = {
        "version": 1,
        "source_sha256": bundle.source_sha256,
        "expected": bundle.expected,
        **totals,
        "graded": totals["passed"] + totals["failed"],
        "review_required": bundle.review_required,
        "gate": gate,
        "runs": runs,
    }
    (output / "bundle.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
