import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "check_conventions", Path(__file__).resolve().parents[2] / "scripts" / "check_conventions.py"
)
assert _spec and _spec.loader
conventions = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conventions)


@pytest.mark.parametrize("name", ["feat/typed-events", "fix/sqlite-lock", "chore/ci-gates", "docs/v0.2"])
def test_valid_branch_names(name):
    assert conventions.check_branch(name) == []


@pytest.mark.parametrize("name", ["main", "feature/x", "feat/", "feat/Upper", "claude/abc-123", "feat/x-"])
def test_invalid_branch_names(name):
    assert conventions.check_branch(name)


@pytest.mark.parametrize(
    "subject",
    [
        "feat: add typed events",
        "fix(storage): close cursors",
        "feat(api)!: drop dict events",
        "Merge pull request #3",
    ],
)
def test_valid_subjects(subject):
    assert conventions.check_subject(subject, "commit") == []


@pytest.mark.parametrize(
    "subject",
    ["Add typed events", "feat:missing space", "feat: trailing period.", "wip: stuff", "feat: " + "x" * 80],
)
def test_invalid_subjects(subject):
    assert conventions.check_subject(subject, "commit")


def test_main_reports_errors(capsys):
    assert conventions.main(["--branch", "bad", "--title", "bad title"]) == 1
    assert "error:" in capsys.readouterr().err
    assert conventions.main(["--branch", "feat/ok", "--title", "feat: ok"]) == 0
