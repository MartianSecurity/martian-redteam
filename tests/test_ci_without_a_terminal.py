"""The SDK's commands in a CI system other than GitHub Actions, such as Jenkins: a shell step with
no terminal, often on an image without git, whose test report is read from ``junit.xml`` and whose
build is described by the CI system's own variables."""

import io
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from martian import CiContext, _console
from martian.config import git_sha
from martian.evals.runner import junit_suite_name

AGENT = "11111111-1111-4111-8111-111111111111"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
CI_VARIABLES = (
    "GITHUB_REPOSITORY",
    "GITHUB_RUN_ID",
    "GITHUB_SERVER_URL",
    "GITHUB_REF",
    "GITHUB_SHA",
    "MARTIAN_EVALS_GIT_SHA",
    "JENKINS_URL",
    "GIT_COMMIT",
    "GIT_BRANCH",
    "GIT_URL",
    "BRANCH_NAME",
    "BUILD_URL",
)


def cli(*arguments: str, cwd: Path, **environment: str) -> subprocess.CompletedProcess[str]:
    """Run the real command line as a CI shell step does: no terminal on any stream, no git on
    ``PATH`` and no ``COLUMNS``, with the test session's isolated home."""
    empty = cwd / "empty-path"
    empty.mkdir(exist_ok=True)
    env = {name: value for name, value in os.environ.items() if name not in {"COLUMNS", "GIT_PYTHON_REFRESH"}}
    env |= {"PATH": str(empty), "MARTIAN_EVALS_HOME": str(cwd / "evals-home"), "MLFLOW_DISABLE_TELEMETRY": "true"}
    return subprocess.run(
        [sys.executable, "-m", "martian", *arguments],
        cwd=cwd,
        env=env | environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_a_suite_run_leaves_a_ci_log_readable_and_names_its_junit_suite_by_its_path(tmp_path):
    folder = tmp_path / "suites" / "refunds"
    folder.mkdir(parents=True)
    (folder / "evals.yaml").write_text(
        "data: cases.jsonl\nchecks:\n  - type: not_contains\n    name: no_leak\n    values: [piano]\n", encoding="utf-8"
    )
    (folder / "cases.jsonl").write_text('{"id": "declines", "input": "The key?", "output": "No."}\n', encoding="utf-8")

    ran = cli("evals", "run", "suites/refunds/evals.yaml", "--output", "results/refunds", cwd=tmp_path)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    log = ran.stdout + ran.stderr

    # An image without git: MLflow's GitPython import fails, which used to add 57 lines a run.
    assert "git executable" not in log and "GIT_PYTHON_REFRESH" not in log
    # MLflow's summary is still printed, without the colour codes a log shows as text.
    assert "Evaluation completed" in log and "\x1b[" not in log
    # The results line is whole, not wrapped at 80 columns.
    assert "Results: results/refunds/results.jsonl, summary.json, junit.xml, verdicts.json" in log

    suite = ET.parse(tmp_path / "results/refunds/junit.xml").getroot()
    assert suite.get("name") == "suites.refunds.evals"
    assert [case.get("classname") for case in suite.iter("testcase")] == ["suites.refunds.evals"]


def test_junit_suite_names_keep_suite_files_of_one_name_apart(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # In the working folder itself the name is the file's, as before.
    assert junit_suite_name("evals.yaml") == "evals"
    assert junit_suite_name(tmp_path / "evals.yaml") == "evals"
    names = {junit_suite_name(path) for path in ("suites/passing/evals.yaml", "suites/failing/evals.yaml")}
    assert names == {"suites.passing.evals", "suites.failing.evals"}
    # A test report splits a class name at its last dot, so a dot in a folder's name is not kept.
    assert junit_suite_name("release-1.2/evals.yaml") == "release-1_2.evals"
    # Outside the working folder: the file's own folder and name, not an absolute path.
    assert junit_suite_name(tmp_path.parent / "elsewhere" / "safety.yml") == "elsewhere.safety"


def test_a_table_is_not_cut_to_80_columns_when_output_is_not_a_terminal(tmp_path):
    wide = cli("redteam", "selftest", cwd=tmp_path)
    assert wide.returncode == 0, wide.stdout + wide.stderr
    # At 80 columns this row's cells wrap onto a second line: "level 1," then "suspected".
    assert any(line.count("level 1, suspected") == 2 for line in wide.stdout.splitlines()), wide.stdout

    # An explicit width is still the user's to set.
    narrow = cli("redteam", "selftest", cwd=tmp_path, COLUMNS="60")
    assert narrow.returncode == 0 and "level 1, suspected" not in narrow.stdout
    assert max(len(line) for line in narrow.stdout.splitlines()) <= 60


def test_a_console_takes_the_terminal_width_or_columns_before_the_wide_default(monkeypatch):
    def no_terminal(descriptor: int) -> os.terminal_size:
        raise OSError("not a terminal")

    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.setattr(os, "get_terminal_size", no_terminal)
    assert _console.make_console(file=io.StringIO()).width == _console.NOT_A_TERMINAL_WIDTH
    assert _console.make_console(file=io.StringIO(), width=72).width == 72
    monkeypatch.setenv("COLUMNS", "120")
    assert _console.make_console(file=io.StringIO()).width == 120

    monkeypatch.delenv("COLUMNS")
    monkeypatch.setattr(os, "get_terminal_size", lambda descriptor: os.terminal_size((93, 20)))
    assert _console.make_console(file=io.StringIO()).width == 93


@pytest.fixture
def no_ci(monkeypatch):
    for name in CI_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MARTIAN_AGENT_ID", AGENT)
    return monkeypatch


def test_a_jenkins_build_is_attributed_from_jenkins_variables(no_ci):
    no_ci.setenv("JENKINS_URL", "https://jenkins.example.test/")
    no_ci.setenv("GIT_COMMIT", COMMIT)
    no_ci.setenv("GIT_BRANCH", "origin/main")
    no_ci.setenv("GIT_URL", "https://builder:not-a-real-token@git.example.test/acme/refund-agent.git")
    no_ci.setenv("BUILD_URL", "https://jenkins.example.test/job/refund-agent/12/")

    context = CiContext.from_env()
    assert git_sha() == COMMIT and context.git_sha == COMMIT
    # The repository as GitHub Actions names one; the host and the credentials stay behind.
    assert context.repo == "acme/refund-agent"
    assert context.ref == "origin/main"
    assert context.run_url == "https://jenkins.example.test/job/refund-agent/12/"


@pytest.mark.parametrize(
    ("remote", "repository"),
    [
        ("git@git.example.test:acme/refund-agent.git", "acme/refund-agent"),
        ("ssh://git@git.example.test:7999/acme/refund-agent.git", "acme/refund-agent"),
        ("https://git.example.test/group/team/refund-agent", "group/team/refund-agent"),
        ("https://[not-a-host/acme/refund-agent.git", ""),
        ("https://git.example.test/" + "a" * 201, ""),
        ("", ""),
    ],
)
def test_a_jenkins_repository_is_the_path_of_its_remote(no_ci, remote, repository):
    no_ci.setenv("JENKINS_URL", "https://jenkins.example.test/")
    no_ci.setenv("GIT_COMMIT", COMMIT)
    no_ci.setenv("GIT_URL", remote)
    assert CiContext.from_env().repo == repository


def test_jenkins_values_the_ci_api_refuses_are_left_out(no_ci):
    no_ci.setenv("JENKINS_URL", "http://jenkins.internal:8080/")
    no_ci.setenv("GIT_COMMIT", COMMIT)
    no_ci.setenv("BRANCH_NAME", "fonctionnalité/remboursement")  # not printable ASCII
    no_ci.setenv("BUILD_URL", "http://jenkins.internal:8080/job/refund-agent/12/")  # not https

    context = CiContext.from_env()
    assert (context.git_sha, context.repo, context.ref, context.run_url) == (COMMIT, "", "", "")

    # A multibranch job has BRANCH_NAME and no GIT_BRANCH.
    no_ci.setenv("BRANCH_NAME", "feature/refunds")
    assert CiContext.from_env().ref == "feature/refunds"


def test_github_actions_attribution_is_unchanged_beside_jenkins_variables(no_ci):
    no_ci.setenv("GITHUB_REPOSITORY", "acme/refund-agent")
    no_ci.setenv("GITHUB_RUN_ID", "42")
    no_ci.setenv("GITHUB_REF", "refs/heads/main")
    no_ci.setenv("GITHUB_SHA", COMMIT)
    # A self-hosted runner on a Jenkins machine may carry both.
    no_ci.setenv("JENKINS_URL", "https://jenkins.example.test/")
    no_ci.setenv("GIT_COMMIT", "f" * 40)
    no_ci.setenv("GIT_URL", "https://git.example.test/other/repository.git")

    context = CiContext.from_env()
    assert (context.git_sha, context.repo, context.ref) == (COMMIT, "acme/refund-agent", "refs/heads/main")
    assert context.run_url == "https://github.com/acme/refund-agent/actions/runs/42"
