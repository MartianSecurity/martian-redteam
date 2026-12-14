"""Self-contained local report. Never embed source excerpts, raw replies or active content."""

from html import escape

from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.report import ScanReport


def render(report: ScanReport) -> str:
    coverage = report.coverage
    files = coverage.files
    rows = []
    for finding in sorted(report.findings, key=lambda f: (f.severity, f.path, f.line_start or 0)):
        location = finding.path + (f":{finding.line_start}" if finding.line_start else "")
        source = "Model review" if finding.evidence_level == EvidenceLevel.ASSESSED else "Scanner rule"
        rows.append(
            f"<tr><td><strong>{finding.severity.value}</strong><br>{source}"
            f"<br>Level {int(finding.evidence_level)}<br>{'Gating' if finding.gating else 'Advisory'}</td>"
            f"<td><b>{escape(finding.title)}</b><br><code>{escape(finding.rule_id)}</code>"
            f"<br>{escape(location)}</td><td>{escape(finding.fix)}</td></tr>"
        )
    if not rows:
        rows.append('<tr><td colspan="3">No findings in the stages that ran. Check coverage before approval.</td></tr>')
    gaps = "".join(
        f"<li>{escape(item.path)} ({escape(item.reason.value)})</li>" for item in (*files.skipped, *files.not_inspected)
    )
    analysis = coverage.analysis
    review = ""
    if analysis.reason != "not_requested":
        incomplete = analysis.state != "ran" or analysis.not_run or analysis.not_fully_read
        reasons = sorted({gap.reason for gap in (*analysis.not_run, *analysis.not_fully_read)})
        if analysis.reason:
            reasons.append(analysis.reason.value)
        review = (
            f"<p>Model review {'incomplete' if incomplete else 'complete'}. "
            f"Completed passes: {analysis.passes_run}. Disagreements: {len(analysis.disagreements)}. "
            f"{escape(', '.join(reasons))}</p>"
        )
    stages = ", ".join(sorted(stage.value for stage in coverage.stages_run))
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Martian Scanner | Local report</title><style>
body{{margin:4% auto;padding:0 3%;max-width:1140px;font:17px/1.5 system-ui;color:#15383c;background:#fafaf8}}
header{{letter-spacing:.1em;font-size:14px;font-weight:700;color:#9e370f}}h1{{margin:12px 0;font-size:32px}}
table{{width:100%;border-collapse:collapse;margin:24px 0}}th,td{{text-align:left;vertical-align:top;
padding:14px;border-bottom:1px solid #c6d3d1;overflow-wrap:anywhere}}th{{background:#193e41;color:white}}
td:first-child{{width:12%}}td:nth-child(2){{width:46%}}strong{{color:#9e370f}}
code{{font-size:14px;color:#16645a;overflow-wrap:anywhere}}tr{{break-inside:avoid}}
</style><header>MARTIAN PROTECT &nbsp; / &nbsp; LOCAL SCANNER</header>
<h1>Findings: {len(report.findings)} &nbsp; · &nbsp; Files read: {files.files_read}</h1>
<code>{escape(report.digest)}</code>
<p>Stages run: {escape(stages)}. No sandbox execution.</p>{review}
<p>Skipped files: {len(files.skipped)} · Uninspected files: {len(files.not_inspected)} ·
Unchecked references: {coverage.references_not_attempted} · Unresolved: {coverage.references_unresolved}</p>
<ul>{gaps}</ul>
<table><thead><tr><th>Evidence</th><th>Finding and location</th><th>Review guidance</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>
<p>Levels describe the evidence behind a finding. Severity runs from S1 (highest) to S5.
Use the JSON report for receipts and full coverage.</p></html>"""
