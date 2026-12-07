#!/usr/bin/env bash
# Run every CI gate locally, in the same order as CI. Agents run this before each commit.
set -euo pipefail
cd "$(dirname "$0")/.."

uv lock --check
uv sync --locked --extra integrations --extra openai --extra anthropic
uv run ruff check src tests examples scripts
uv run ruff format --check src tests examples scripts
uv run mypy src
uv run pytest -q --cov=tenet_harness --cov-report=term-missing:skip-covered
branch="$(git rev-parse --abbrev-ref HEAD)"
if [ "$branch" != "main" ]; then
  git fetch -q origin main || true
  python3 scripts/check_conventions.py --branch "$branch" --range "origin/main..HEAD"
fi
echo "all gates passed"
