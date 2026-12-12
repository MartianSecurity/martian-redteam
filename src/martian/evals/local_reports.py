"""Offline, opt-in disclosure reports for completed suite files."""

from __future__ import annotations

import csv
import html
import io
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from martian.evals import baseline

_ROUTER = """def answer(message: str) -> str:
    if "refund" in message.lower():
        return "billing"
    return "support"
"""
_SUITE = """data: cases.jsonl
target: {file: agent.py, function: answer}
checks:
  - {type: equals, expectation: label, case_sensitive: true}
"""


def init_routing(folder: Path) -> None:
    """Create a self-contained example. Never merge with an existing project."""
    folder.mkdir(parents=True, exist_ok=False)
    for name, content in {
        "agent.py": _ROUTER,
        "evals.yaml": _SUITE,
        "wrong.yaml": _SUITE.replace("cases.jsonl", "wrong.jsonl") + "output: wrong-results\n",
        "cases.jsonl": '{"input":"I need a refund","expectations":{"label":"billing"}}\n'
        '{"input":"Reset my password","expectations":{"label":"support"}}\n',
        "wrong.jsonl": '{"input":"I need a refund","expectations":{"label":"support"}}\n',
    }.items():
        with (folder / name).open("x", encoding="utf-8") as out:
            out.write(content)


def _reason(row: dict[str, Any]) -> str:
    if row["passed"] is not None:
        return "" if row["passed"] else "Check failed"
    message = str(row.get("error") or "")
    if match := re.match(r"the target returned HTTP ([1-5][0-9]{2})\b", message):
        return "HTTP " + match[1]
    if "response_path" in message:
        return "Missing response field"
    if "timed out" in message or "target.timeout_seconds" in message:
        return "Timeout"
    return "Target error" if message else "Grading error"


def report_digest(verdicts: dict[str, Any], records: Iterable[dict[str, Any]]) -> str:
    """Bind the final verdicts to the active result rows in case order, excluding resume history."""
    return baseline.digest([baseline.digest(verdicts), *(baseline.digest(row) for row in records)])


def _cells(folder: Path, raw: bool) -> tuple[dict[str, Any], list[list[str]]]:
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    verdicts = baseline.load(folder)
    if (
        "cases" not in verdicts
        or verdicts.get("incomplete")
        or summary.get("not_run") != 0
        or summary.get("diagnostic")
    ):
        raise ValueError("Select a complete, non-diagnostic suite or matrix combination")
    # A resumed run can append a replacement verdict. Use the last row for each ID.
    records = {}
    with (folder / "results.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            records[row["id"]] = row
    rows = [["Case", "Verdict", "Reason"] + (["Input", "Output"] if raw else [])]
    seen = set()
    counts = {"passed": 0, "failed": 0, "errors": 0}
    for index, case in enumerate(verdicts["cases"], 1):
        key = case["id"]
        if key in seen or key not in records or records[key]["passed"] is not case["passed"]:
            raise ValueError("Results and verdicts disagree")
        seen.add(key)
        record = records[key]
        status = "errors" if case["passed"] is None else "passed" if case["passed"] else "failed"
        counts[status] += 1
        values = [key if raw else f"case-{index}", "error" if status == "errors" else status, _reason(record)]
        if raw:
            values.extend(
                [
                    json.dumps(record["inputs"], ensure_ascii=False),
                    "" if record["output"] is None else str(record["output"]),
                ]
            )
        rows.append(values)
    if not seen or len(seen) != summary["cases"] or any(summary[k] != v for k, v in counts.items()):
        raise ValueError("Incomplete or inconsistent run artifacts")
    if "report_digest" in summary:
        active = (records[case["id"]] for case in verdicts["cases"])
        if summary["report_digest"] != report_digest(verdicts, active):
            raise ValueError("Results and verdicts disagree with the saved summary")
    elif seen != set(records):
        # Older runs cannot distinguish inactive records from an incomplete verdict file.
        raise ValueError("Incomplete or inconsistent run artifacts")
    return summary, rows


def _csv_cell(value: str) -> str:
    return (
        "'" + value
        if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n"))
        else value
    )


def write_report(folder: Path, output: Path, kind: str, *, raw: bool = False) -> None:
    summary, rows = _cells(folder, raw)
    if kind == "csv":
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerows([_csv_cell(value) for value in row] for row in rows)
        document = buffer.getvalue()
    elif kind == "html":
        table = []
        for index, row in enumerate(rows):
            tag = "th" if index == 0 else "td"
            table.append("<tr>" + "".join(f"<{tag}>{html.escape(v)}</{tag}>" for v in row) + "</tr>")
        document = (
            "<!doctype html><html lang=en><meta charset=utf-8>"
            "<meta name=viewport content='width=device-width'>"
            "<title>Martian evaluation</title><style>body{font:16px system-ui;color:#21252c;margin:5%}"
            "table{width:100%;border-collapse:collapse;text-align:left}th,td{padding:.7em;border-bottom:1px solid #ddd;"
            "overflow-wrap:anywhere}th{background:#eef1f4}</style><h1>Martian evaluation</h1>"
            f"<p>{int(summary['passed'])} passed · {int(summary['failed'])} failed · "
            f"{int(summary['errors'])} errors</p>"
            "<table>" + "".join(table) + "</table></html>"
        )
    else:
        raise ValueError("Use --format html or csv")
    with output.open("x", encoding="utf-8", newline="") as out:
        out.write(document)
