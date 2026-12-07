"""Check branch names, PR titles and commit subjects against the project's conventions.

Used by CI on every pull request and runnable locally (see CONTRIBUTING.md). Several agents and people
commit to this repository in parallel; consistent, typed history keeps reviews and changelogs cheap.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

TYPES = ("feat", "fix", "chore", "docs", "refactor", "test", "ci", "perf", "build", "style", "revert")
BRANCH_RE = re.compile(rf"^({'|'.join(TYPES)})/[a-z0-9][a-z0-9._-]*[a-z0-9]$")
SUBJECT_RE = re.compile(rf"^({'|'.join(TYPES)})(\([a-z0-9._-]+\))?!?: \S.*$")
MAX_SUBJECT = 72
EXEMPT_SUBJECT = re.compile(r"^(Merge |Revert \")")


def check_branch(name: str) -> list[str]:
    if BRANCH_RE.match(name):
        return []
    return [f"branch {name!r} must look like <type>/<short-kebab-name>, type one of {', '.join(TYPES)}"]


def check_subject(subject: str, what: str) -> list[str]:
    if EXEMPT_SUBJECT.match(subject):
        return []
    errors = []
    if not SUBJECT_RE.match(subject):
        errors.append(f"{what} {subject!r} must follow Conventional Commits: <type>(<scope>)?: <summary>")
    if len(subject) > MAX_SUBJECT:
        errors.append(f"{what} {subject!r} is longer than {MAX_SUBJECT} characters")
    if subject.endswith("."):
        errors.append(f"{what} {subject!r} must not end with a period")
    return errors


def commit_subjects(revision_range: str) -> list[str]:
    output = subprocess.run(
        ["git", "log", "--no-merges", "--format=%s", revision_range],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line for line in output.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch")
    parser.add_argument("--title")
    parser.add_argument("--range", dest="revision_range", help="git revision range, e.g. origin/main..HEAD")
    args = parser.parse_args(argv)

    errors: list[str] = []
    if args.branch:
        errors += check_branch(args.branch)
    if args.title:
        errors += check_subject(args.title, "PR title")
    if args.revision_range:
        subjects = commit_subjects(args.revision_range)
        if not subjects:
            errors.append(f"no commits in {args.revision_range}; empty pull requests are not allowed")
        for subject in subjects:
            errors += check_subject(subject, "commit")

    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if not errors:
        print("conventions: ok")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
