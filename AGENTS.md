# Working on tenet-harness (agents and people)

Several agents and people may work on this repository in parallel. These rules keep `main` green and the
history readable.

## Flow

1. Start from the latest `main`: `git fetch origin main && git switch -c <type>/<short-name> origin/main`.
2. Branch names: `<type>/<kebab-name>`, `type` one of `feat fix chore docs refactor test ci perf build style revert`.
3. Commit messages follow Conventional Commits (`feat(runtime): add typed events`), subject at most 72
   characters, no trailing period. Every commit must change behaviour, tests, docs or tooling: no empty commits.
4. Before every push run `scripts/check.sh`. It runs exactly what CI runs.
5. Open a pull request against `main` with the template filled in. The PR title follows the same convention.
6. Merge only when the `ci-ok` check is green. Use **rebase merge** so individual commits land on `main`.
   Delete the branch after merging.
7. After the merge, confirm that the CI run on `main` is green too. If it is not, fix it before anything else.

## Gates (all enforced in CI, summarised by the `ci-ok` job)

| Gate | Command |
| --- | --- |
| Lockfile is current | `uv lock --check` |
| Lint (pycodestyle, pyflakes, isort, bugbear, pyupgrade, simplify, pytest style, ruff rules) | `uv run ruff check src tests examples scripts` |
| Formatting | `uv run ruff format --check src tests examples scripts` |
| Types (`mypy --strict` on the whole package) | `uv run mypy src` |
| Tests on 3.11 / 3.12 / 3.13 (with a PostgreSQL service), coverage >= 90 % | `uv run pytest -q --cov=tenet_harness` |
| Core imports without optional extras | `uv sync --no-dev` then `import tenet_harness` |
| Wheel builds and installs | `uv build` |
| No secrets | gitleaks |
| Branch, PR title and commit conventions | `scripts/check_conventions.py` |

## Code rules

- Optional dependencies (MCP, OpenTelemetry, Postgres, HTTP server) live behind extras and are imported lazily;
  the core package must import with only the base dependencies.
- Tests are deterministic and offline. Use `tenet_harness.testing.FakeProvider`, never a real model or network.
  The only server they talk to is the throwaway PostgreSQL that `scripts/check.sh` starts (`scripts/test-postgres.sh`)
  or CI provides; `TENET_REQUIRE_POSTGRES=1` turns a missing server into a failure instead of a skip.
- Keep public names exported from `tenet_harness/__init__.py` and documented in README when they change.
- Typing: the whole package is checked with `mypy --strict` (`strict = true`, plus `warn_unreachable`). Never add a
  `[[tool.mypy.overrides]]` block that relaxes a `tenet_harness` module; `tests/unit/test_typing_config.py` fails if
  one appears. A `# type: ignore[code]` needs the error code and a comment saying why.
- Lint: the rule set lives in `[tool.ruff.lint]`. Fix findings rather than suppressing them; a `# noqa: CODE` needs a
  reason on the same line, and widening `ignore` needs the reason written next to the rule.
- `pytest.raises` always names the specific exception and a `match=` (or checks `.code` on `HarnessError`s).
- Never weaken a gate (lower coverage, skip a test, add `# type: ignore` without a reason) to get green.

## Roadmap work

`PLAN.md` lists the daily work items. Take the first unchecked one, deliver it through the flow above and tick
it in the same pull request.
