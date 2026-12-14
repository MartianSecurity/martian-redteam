# Scanner

The base SDK includes the local Scanner. It reads add-on files without executing their hooks, installing packages or starting servers. It works without a Martian account, the private worker or a sandbox. Use the checkout containing this guide until a release includes these commands.

## Try the example

From the SDK repository on Python 3.12 or later, run the following commands in a fresh virtual environment.

```bash
python -m pip install .
martian scan examples/scanner/notes --format text
martian scanner scan examples/scanner/notes/skills/notes/SKILL.md
martian scan examples/scanner/notes/.mcp.json --format text
martian scan examples/scanner/notes --format html -o review.html
```

The Notes plugin includes a skill, hooks, an MCP configuration and a plugin manifest. The offline rules flag two unpinned dependencies at S3. Two references remain unchecked. Scan a whole plugin folder to keep related files and client-specific paths together. A single file has only its basename for context. Both `martian scan` and `martian scanner scan` accept a path. The default output is JSON. Use a fresh output path outside the input tree. The CLI refuses to overwrite an existing file.

**Handling results.** JSON can contain paths, excerpts, receipt text and identifiers. Detected secrets are redacted, but treat the output as sensitive. The HTML summary omits source excerpts and raw replies. Review filenames before sharing. The SDK never applies fixes or modifies the scanned files. Keep large or untrusted inputs in a resource-limited job with read-only inputs. A local scan runs in your process.

## Local dashboard

In a clean Python 3.12+ virtual environment, install the SDK and start its bundled interface.

```bash
pip install martian-sdk
martian ui
```

Keep the local server on loopback. Leave `MARTIAN_EVALS_UI_DIR` unset to use the packaged UI.
Open **Scanner → Scans → New scan**. Select a folder, files or a single ZIP, or choose the
included example MCP configuration. Check the selected paths, name the scan and click
**Run scan**. Prefer the complete folder so the SDK sees hidden configuration and related
files. A single file keeps only its filename. Limits are 500 files and 10 MiB total. ZIPs
must also fit the extraction limits. A refused member prevents the scan.

The SDK identifies components from the input and applies the same offline policy as
`martian scan PATH --fail-on S2`. Expand **Coverage** to check the digest, recognized
components, stages and gaps. Open a finding to see its rule, location, evidence level
and suggested change. Download **HTML** for review or **JSON** for full details.
**Findings** searches occurrences across saved scans. Repeated inputs can produce repeated
findings. History is shared across projects in the same data directory. CLI reports stay
in their own output files. Use the CLI for other model endpoints, reference lookups and CI policy.

### Bedrock GLM review

Static checks run by default. To offer an optional paid review, provide the server process
with `AWS_BEARER_TOKEN_BEDROCK` from an approved secret store. Set the region where your
account has access to `zai.glm-5` before starting the UI. With the SDK virtual environment active, run the following.

```bash
export MARTIAN_SCANNER_BEDROCK_REGION=us-west-2
martian ui
```

The SDK constructs the regional Bedrock runtime endpoint with the OpenAI-compatible
`/openai/v1/chat/completions` path. A configured status only means a region and token
are present. It does not check account access or send a paid request.

1. In **New scan**, choose a skill or plugin folder with a stated purpose. Check the paths.
2. Select **Add Bedrock GLM review**. Check the model and region. Approve sending this
   selection and the model charges, then click **Run scan with GLM**. Changing files
   clears approval. Keep the page open while the server works.
3. Read the completed passes and counts. In **All sources**, switch between **Static rules**
   and **Bedrock GLM**. Compare issue locations and whether each finding meets the S2 gate.
   A model finding can be advisory even at S2. The SDK checks citations against the input.
   It neither executes the add-on nor verifies that a described action happened.
4. Expand **Concerns without agreement** when present. A difference between passes is
   separate from an agreed finding. Inspect **Coverage** for unread text and skipped passes.
   No eligible text, failed requests, missing passes and unread passages leave a required
   review incomplete. A stored report may still contain the static findings.

The SDK requests two passes per eligible subject, with at most twelve model requests per scan.
This path sends selected content to Bedrock. It does not fetch linked resources or start a
sandbox. See [data handling](security-and-data.md#local-scanner-data) before using it.

### Local HTTP API

The single-user HTTP API is under `/v1/local/scanner/scans`.

| Method and path relative to the base | Result |
| --- | --- |
| `POST` at the base | JSON with `name` and `files`. Each entry has a relative `path` and base64 `data`. Returns the saved summary and UUID with status 201. |
| `GET` at the base | Scan summaries, newest first |
| `GET /review` | Server configuration status, region, model, passes, request limit and busy state. No credential or paid call. |
| `GET /findings` | Findings grouped by scan, without source excerpts |
| `GET /{id}` | Summary, digest, coverage and findings |
| `GET /{id}/report.html` or `GET /{id}/report.json` | Downloadable SDK report |

The default POST runs offline. Bedrock review requires `review: "bedrock_glm"`,
`allow_model_cost: true` and a fresh UUID in `request_id`. The ID becomes the saved scan ID.
The server rejects browser-supplied endpoint and credential fields. Missing approval returns
422. Unconfigured review and reuse of a completed ID return 409. A 201 response confirms
report storage. Check its `gate` and `coverage.analysis` before treating the review as complete.

Only one upload runs at a time per process. A second receives 409. Requests above 16 MiB
receive 413. No server-side input path is accepted. Check history after a lost connection
before trying again. See [local report storage](security-and-data.md#local-scanner-data).

## Python

```python
from martian.scanner import gate, scan

report = scan("examples/scanner/notes")
for finding in report.findings:
    print(finding.rule_id, finding.severity.value, finding.path, finding.line_start)
print(report.digest, report.coverage.references_not_attempted)
print(gate(report, "S3"))
```

Use `report.to_json()` for the JSON-compatible dictionary. The lower-level `run_scan(Path(...))` also returns the parsed inventory. It accepts resolver sessions, client versions, allowed sources, credibility settings, an optional fetcher and an analyst. `run_inventory` returns only the inventory. For custom model review, implement `Analyst.analyse` with the types in `martian.scanner.assess`.

## CI

```bash
martian scan examples/scanner/notes --fail-on S3 -o notes.json
martian ci --scan-path examples/scanner/notes --output results/notes
```

The first command deliberately exits 1. The second records `results/notes/scanner.json` and checks gating findings at S2 or higher. The CI runner also applies the headless-agent policy. With `--evals-path` or `--redteam-config`, the local scan must pass before a persisted session starts. Its JSON stays separate from the session receipt. Scanner alone requires neither the Evals extra nor a backend. Use new output directories per job. Preserve the exit code. Keep raw JSON private. Publish a limited summary when the CI artifact reader runs under a different account. See the [Jenkins example](sdk-and-ci.md#local-scanner-gate).

| Exit | Meaning |
| --- | --- |
| 0 | Report written or printed. With a threshold, no gating finding reached it. |
| 1 | A gating finding met or exceeded the severity threshold. S1 is highest, S5 lowest. |
| 2 | Input, configuration or reporting error. A gated scan also refuses empty, skipped or uninspected file coverage and incomplete fetch or assessment work. |

Without `--fail-on`, ordinary findings do not change the exit code. `--require-references` returns 2 for unresolved or unattempted references. External references are normally unchecked offline. A zero finding count does not establish coverage. Inspect `coverage.files`, `coverage.stages_run`, reference counts, model gaps and per-category results. A finding's evidence level describes what was established independently of its severity. The SDK performs no sandbox observation. A report never launches a Red Team run.

## Network and model options

- Local paths default to offline. `--resolve` permits reference lookups. Bound them with `--allow-host` and `--max-requests`. A proxy requires an allow-list. `--fetch-depth N` adds bounded content retrieval with resolution. Restrict egress in CI when the input is untrusted. The registry, reference resolver and MCP listing each have separate request budgets.
- `--registry` fetches one named source. Choose `mcp_registry` for an official MCP Registry name, `skill` for a GitHub owner/repository with optional `--subpath`, or `pypi` or `npm` for a package. Use `--version` for a published version or Git ref. The JSON includes source receipts. Registry acquisition is separate from resolving links inside the package. Remote MCP metadata does not expose the implementation. The optional GitHub token is read from `MARTIAN_SCANNER_GITHUB_TOKEN`.
- `--list-servers` requires an explicit approved host via `--allow-host`. It reads advertised MCP metadata. For offline use, parse a saved listing with `martian scanner tools`.
- `--model MODEL_ID` explicitly sends selected passages, stated purpose and facts to the OpenAI-compatible chat endpoint in `OPENAI_API_BASE`, using `OPENAI_API_KEY`. Only use an approved endpoint and approved inputs. This route is independent of reference allow-lists and can incur costs. The default assessment has two passes and at most twelve requests. The SDK verifies citations and only adds findings. Invalid replies, missing passes or unread material cannot silently pass a requested model review. Check `coverage.analysis`. No model is used by default.
- `--client-version CLIENT=VERSION`, `--min-maturity`, `--allowed-sources` and `--credibility-policy` tailor checks. Consult `martian scan --help` for the complete option list.

## Other commands

| Command after `martian scanner` | Output |
| --- | --- |
| `inventory FOLDER` | Files, hashes, coverage and parsed artifacts |
| `bundle ARCHIVE` | Safe ZIP or tar inventory with refused members. Use `--scratch EMPTY_FOLDER` to retain files for inspection. Review refusals before scanning that folder. |
| `tools CAPTURE.json --name NAME` | Saved MCP tool definitions |
| `bom FOLDER` | CycloneDX 1.6 AI bill of materials |
| `capabilities FOLDER` | Agent tools and delegation graph |
| `capability-diff BASE HEAD` | Changes in agent capabilities |
| `advisory-db build SOURCES... --out FILE` | Local OSV database usable with `martian scan --advisory-db FILE` |
| `rules` or `rules --notices` | Rule metadata, hashes and third-party notices |

## Maintaining the packs

The initial port comes from Martian Security's Scanner revision `7809040062b88704e7de06e6afed72518f0bd161`. The SDK owns its copy. Keep the detection logic, coverage contracts and published rule inputs aligned when porting changes. The SDK stores its own first-party pack versions because the Python module paths are part of the hash. Imported packs retain their upstream attribution, file checksums and notices. Inspect `src/martian/scanner/rules/register.json` and run `python scripts/rule_versions.py` before release. Use `python scripts/rule_versions.py record PACK "description of the change"` for an intentional content change. Never bypass an integrity failure.
