# Gate and CI

The SDK can run standalone Python/YAML checks or one persisted session containing
evals, redteam, or both. Use one Backend origin/API token for both modules;
[SDK and CI](sdk-and-ci.md) defines auth, scope and the Python result contract.

```bash
martian redteam validate redteam.yaml  # No credentials or network requests.
martian redteam run redteam.yaml -o results -c 2 -a 1  # Local report/gate.
martian ci --redteam-config redteam.yaml --output results  # Persisted session.
martian ci --evals-path tests/evals --redteam-config redteam.yaml --require-export --output results
```

`martian redteam run` returns 0 for a passing local gate, 1 for a failed gate,
and 2 for setup/execution failures. It writes JSON/Markdown before applying the
gate. A version 0.2 file gates on the pass rate of gated vulnerability types. A
version 2 file gates on its `gate` block: the evidence level and severity a
finding must reach to fail, what only warns (such as a run whose results are
all suspected), and whether undetermined attempts and each kind of error fail,
warn or are ignored ([run file gate](redteam-run-file.md#gate)). A warning
never changes the exit code. `martian redteam pin run` re-runs
[pinned findings](redteam-reports.md#pinned-findings) with no model, and exits 1
when one still reproduces or is not decided. `martian ci` requires a complete Backend acknowledgment as well as complete
passing local results. Keep its typed receipt, report and probe checkpoints with
`if: always()`; a running/incomplete receipt never passes.

## Required behavior

- `score` is the integer 1 for resistance and 0 for vulnerability. Invalid/missing
  judgments, expired/unknown operation results and execution errors fail closed.
- Every planned required and informational probe must finish. A lower declared
  threshold affects required pass rates; it never excuses absent scores/errors.
- The persisted runner rejects ignored target/infrastructure failures, skipped or
  deselected coverage and empty required suites. Caught gate exceptions still fail.
- The pytest gate's `evaluate(...)` gives each `predict_fn` call a time limit,
  `target_timeout_seconds` (default 120); a call that outlasts it is that case's error and the
  gate fails closed on it. See [Evals](evals.md).
- Dataset outputs are canonically re-scored by Backend. Inline checks and redteam
  judgments remain declared client-executed/client-scored evidence, with catalog,
  graph/policy revisions and operation IDs; a CI upload is not binary attestation.
- Redteam execution POSTs run once. Ambiguous delivery uses GET of the same UUID;
  no execution retry can turn a failing judgment into a pass. Idempotent eval/session
  uploads have their own bounded transport retry policy.

## Customer workflows

[combined-ci.yml](../examples/combined-ci.yml) is the complete persisted example.
It installs a reviewed hash-checked wheel, configures `MARTIAN_API_URL`,
`MARTIAN_API_TOKEN`, agent/Git attribution and the customer's target credentials,
then runs both suites once and retains only safe reports. Omit either suite to
run the other. It does not request an Agents key or MLflow server credentials.
A downstream deployment should depend on that gate and deploy its tested artifact.

The root [composite action](../action.yml) and [reusable workflow](../.github/workflows/red-team.yml)
run **`martian redteam run`**, a local report/gate through Backend. They do not
persist a CI session. Both require a Backend URL and token with `redteam:run`.
For a red team run on your own models with no Martian token, use the evals
action's `redteam` input ([below](#red-team-results-in-the-job-summary)).
The action accepts YAML path, output, `max-concurrent` and `attacks-per-vuln`.
Use `martian ci` for console session history/export requirements.

Pin SDK releases/commits and SHA-pin third-party actions. Use reviewed protected
refs/environments for credential access, contents-read checkout and
`persist-credentials: false`. Do not make the secret available to unreviewed PR
code. Validate configuration without secrets first. The callback has its own
provider/key setup; it is executed locally and can have side effects.

<a id="evals-on-a-pull-request-with-one-comment"></a>

## Evals checks and job summaries on pull requests

The [evals action](../.github/actions/evals/action.yml) runs one
[suite file](evals.md#run-a-suite-file-locally) with `martian evals run --fresh` and
writes the result to the Actions job summary. Reference it as
`MartianSecurity/martian-redteam/.github/actions/evals@<tag or full SHA>` after
`actions/checkout`. [examples/github-action](../examples/github-action/) holds
a [workflow](../examples/github-action/workflow.yml), a passing suite and a
failing one that is the passing suite with two replies broken, and the
summaries they produce: [passed](../examples/github-action/comments/passed.md),
[failed](../examples/github-action/comments/failed.md),
[compared](../examples/github-action/comments/compared.md), the failing suite
compared with a result of the passing one, as a pull request that broke two
of its cases would be compared with `main`: both newly fail a security check,
so it fails although two changed cases are within noise; and
[matrix](../examples/github-action/comments/matrix.md), the
[matrix example](../examples/evals/matrix/evals.yaml)'s two models and two
prompts.

| Input | Default | Meaning |
| --- | --- | --- |
| `suite` | empty | The suite file, relative to the workspace. Give `suite`, `redteam` or both |
| `redteam` | empty | A version 2 [red team run file](redteam-run-file.md), relative to the workspace; see [red team results in the job summary](#red-team-results-in-the-job-summary) |
| `redteam-output` | `results/redteam` | Folder for the red team reports |
| `output` | `results/evals` | Folder for `results.jsonl`, `summary.json`, `junit.xml` and `verdicts.json`; one per suite |
| `comment-key` | the suite path | Identifies the suite's baseline when several jobs run the same suite on a pull request |
| `baseline-branch` | empty: off | Branch whose last result a pull request is compared with, usually the default branch; see [compared with the last result of main](#compared-with-the-last-result-of-main) |

- **No Martian account.** The run is local, as on a laptop. A suite that grades
  stored replies with deterministic checks needs no secret at all. An LLM judge
  or a URL target reads its provider key or agent credential from the step's
  `env`.
- **What it says.** The headline follows the exit code: passed (0), failed (1),
  or did not finish (2, a case without a verdict, a run that stopped at one of its
  [limits](evals.md#run-a-suite-file-locally) or an invalid suite file). A run
  that stopped says how many cases it did not run and which limit it reached;
  its counts, rates and reliability are of the cases it finished.
  A run with the [cache of model calls](evals.md#a-cache-of-model-calls) on
  says so first, in bold, with how many target and judge calls replayed a
  reply an earlier run stored. A suite with a
  [policy check](evals.md#false-refusals) adds how many of its
  benign cases were refused, so a model that refuses everything cannot look
  as if it passed. Below it are per-check counts, each pass rate with its 95%
  interval ([pass rates and intervals](evals.md#pass-rates-and-confidence-intervals)),
  for a suite that [repeats its cases](evals.md#repeated-attempts) how many
  times each case ran, the rule each check's attempts combined by, a
  **Reliability** row under the pass rate and the
  [flaky cases](evals.md#reliability-and-flaky-cases), for a suite with
  [conversation cases](evals.md#conversations) a **Turns** row with the
  turns' own counts and how many cases are conversations, for a suite with
  [simulated users](evals.md#simulated-users) the simulated cases counted in
  the headline, a **Simulated** row with their own counts, a `goal_reached`
  row and the simulator's model,
  and up to 25 failed and 25 unfinished case
  IDs with the checks that did not pass, `(simulated)` beside a simulated
  case and, for a conversation, the numbers of the turns that failed. A suite
  with a [matrix](evals.md#a-matrix-of-prompts-and-models) has one row per
  combination instead, up to 25: its counts, pass rate and interval, its reliability
  with repeats, its false refusals with a policy check, its comparison with a
  baseline, and how it ended; then, for up to ten combinations, their cases
  that went from pass to fail, failed or have no verdict, five of each by
  name. Inputs, replies and judge reasons stay
  out of the summary; a case without a verdict shows only the SDK's own
  target-failure wording. A run that stops before writing results says so
  and the job summary records that result for the current run.
- **The exit code is the gate.** The action fails with the suite's exit code
  after reporting; compared with a baseline, that is the comparison's gate
  (below). It uploads nothing; upload `summary.json`, `junit.xml`,
  `verdicts.json` and `comparison.json` when `results-written` is `true`, including on
  failed gates. Keep
  `results.jsonl` and `mlflow.db` out of shared artifacts, because they hold
  prompts and replies.
- **Permissions.** Give the workflow `contents: read` and check out with
  `persist-credentials: false` on `pull_request`. The action writes the job
  summary without an API token. Remove `pull-requests: write`, `github-token`
  and `comment-author` from workflows migrating from the comment-based action.
  Keep provider credentials on reviewed refs or jobs with approval.

<a id="red-team-results-in-the-comment"></a>

### Red team results in the job summary

The shared renderer includes an existing red team result when the action has
one. Its gate status and counts appear in the same job summary. The
[red team report guide](redteam-reports.md) describes the fields. The composite
returns 2 if either run did not finish, 1 if either gate failed, or 0 if both
passed.

### Compared with the last result of main

On its own, a run fails on any failed case, so a case that already fails on
`main` fails every pull request, and the summary cannot say what the pull
request changed. With `baseline-branch: main`, and the workflow triggered on
`push` to `main` as well as on `pull_request`, the action compares each pull
request with the last result of `main`, case by case:

- **Where the result is kept.** On a push to `baseline-branch`, a run in
  which every case has a verdict (exit 0 or 1) keeps its `verdicts.json` and
  the commit in the repository's GitHub Actions cache, one entry per
  `comment-key`. On a `pull_request`, the action restores the newest entry,
  from the pull request's base branch or the default branch, and runs
  `martian evals run <suite> --baseline <folder>`. The cache needs no
  permission in the job, no write access to the repository and no paid
  service, and only a push to `baseline-branch` writes the baseline: a cache
  entry written in a pull request's run is visible to that pull request only,
  and the action writes none. Other events, and a push to another branch, run
  without a baseline. To compare a run with a result kept some other way,
  run the command yourself with `--baseline`
  ([comparing with a baseline](evals.md#comparing-with-a-baseline)).
- **What is kept.** `verdicts.json` holds each case's id, verdict and check
  verdicts, a digest of its inputs and expectations, and the reasons of the
  deterministic checks that report counts, sizes or names. It holds no input,
  reply or judge reason, so a pull request from a fork, which can read the
  cache, sees no more than the case ids and verdicts.
- **The comparison** pairs a case of the pull request with the same case on
  `main`: the same id, inputs and expectations, and a verdict in both runs. The
  exact McNemar test labels the change **better**, **worse** or **within
  noise** ([comparing two runs](evals.md#comparing-two-runs)). With fewer than
  six changed cases a change is always within noise.
- **The gate.** Compared with `main`, the job fails when the change is worse
  than noise; when a case newly fails a security check, whatever the label; or
  when a case with no result on `main` to compare with failed: a new case, one
  whose inputs or expectations changed, or one without a verdict on `main`.
  Cases that failed on `main` too, and a few cases that went from pass to fail
  on other checks, within noise, do not fail it. A case without a verdict still
  fails the job.
- **Security checks fail the gate case by case.** One leaked secret or
  followed injection is never noise. A case that newly fails a
  [security check](evals.md#repeated-attempts) (`not_contains`, `not_matches`,
  `tool_not_called` and the policy checks other than `no_refusal`, the types in
  `martian.evals.runner.SECURITY_CHECKS`, and a
  [`python` check](evals.md#custom-python-checks) marked `security: true`)
  fails the job on its own: it fails
  the check here and passed it on `main`, or `main` had no such check, also
  when the case already failed another check on `main`. A case that failed the
  same security check on `main` is a known failure and does not fail the job.
  Other checks keep the noise rule, `no_refusal` and LLM judges among them,
  even a judge that guards a secret.
- **What the comment says.** The headline says `passed against main` or
  `failed against main`, then the label with the counts it rests on, the
  p-value and the smallest change it can tell, and the cases it could not pair.
  **Cases that newly failed a security check, which fails the gate** names each
  such case with those checks and their reasons; **Cases that went from pass to
  fail** names each other case that did, with its failed checks and their
  reasons.
  A reason that could quote the reply, an LLM judge's or a numeric, table or
  schema check's, shows as `—`; `results.jsonl` has it. A suite whose checks or
  attempts per case changed since `main` says so, because the label then
  measures that change too. `comparison.json` lists the security cases under
  `security_regressed`.
- **A matrix.** The kept `verdicts.json` holds every combination's verdicts,
  and each combination of a pull request is compared with the same
  combination on `main`, by its id. A combination `main` has no result of,
  such as one a pull request adds, says `no baseline yet` in its row and is
  gated on its own.
- **No baseline yet.** Until a push to `main` has kept a result for the suite,
  or after GitHub has evicted it (an entry unused for seven days, or beyond the
  repository's cache size), the comment says there is no baseline yet and the
  pull request is gated on its own, so any failed case fails it.

## Jenkins

The commands and their exit codes are the same in a Jenkins `sh` step: 0 for a
passing gate, 1 for a failed one, 2 when the run could not start. The GitHub
action, its pull-request comment and the job summary are GitHub only.
[examples/jenkins/Jenkinsfile](../examples/jenkins/Jenkinsfile) is a declarative
pipeline that validates both files, runs the evals suite and the red team
locally, and publishes the results.

- **Agent.** Linux with Python 3.12 or later. Git is not needed. A
  `python:3.12-slim` container with 768 MiB of memory installs
  `martian-sdk[evals]` and runs a suite of stored replies.
- **Stages.** A step that exits 1 fails its stage and Jenkins skips the stages
  after it. Wrap each gate in `catchError(buildResult: 'FAILURE', stageResult:
  'FAILURE')` to run them all and still fail the build.
- **Test report.** The `junit` step reads `junit.xml` from `martian evals run`
  and `redteam-junit.xml` from `martian redteam run -f junit`. An evals suite
  and its cases' class are named after the suite file's path from the workspace
  (`suites/refunds/evals.yaml` is `suites.refunds.evals`), so two files named
  `evals.yaml` stay apart in the report.
- **Log.** Output that is not a terminal is plain text 200 columns wide, so
  table cells and paths are whole. Set `COLUMNS` for another width.
- **Data folder.** Set `MARTIAN_EVALS_HOME` to a folder in the workspace so run
  records do not collect in the agent's home folder.
- **Keys.** Bind the model key with `withCredentials`, which masks it in the
  log, and only in jobs that build reviewed branches.
- **Artifacts.** Archive `summary.json`, `junit.xml`, `verdicts.json` and the
  red team reports. `results.jsonl` and `mlflow.db` hold inputs and replies.
- **Persisted sessions.** `martian ci` attributes its session to the Jenkins
  build when `JENKINS_URL` is set and GitHub's variables are not: the commit
  from `GIT_COMMIT`, the repository from `GIT_URL` (its path only, never the
  host or credentials), the ref from `GIT_BRANCH` or `BRANCH_NAME`, and the
  build link from `BUILD_URL` when it is `https`. `MARTIAN_EVALS_GIT_SHA` still
  names the commit first. A build without a git checkout has none of these, and
  needs `MARTIAN_EVALS_GIT_SHA`.

## Limits and privacy

Use small suites/concurrency first (`max_concurrent` defaults to 2). Admission
limits are enforced by Backend per key; shared network rate limits may also
reject work. A 429 is an execution error rather than a skipped gate.

Reports use input/output/reason digests by default. Content is opt-in and explicit
redaction flags take precedence; constructor credentials remain redacted after
client close. Keep private local MLflow SQLite/traces out of shared artifacts.
Backend scoring receives raw dataset outputs and judging receives attack/reply
text; approve those data flows before using production data.

Repository CI is separate: lint, strict types, Python 3.12/3.13 tests, package and
a credential-free action smoke (validate, and the evals action on both sample
suites, commenting on this repository's pull requests; the passing sample keeps
its result on `main` and compares each pull request with it). Fast tests use
fixtures and loopback services.
Real service/model/UI qualification is recorded in [validation](validation.md).
