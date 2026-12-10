"""Guards on the typing configuration: strict modules may be added, never silently dropped."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = {
    "tenet_harness.agents",
    "tenet_harness.errors",
    "tenet_harness.events",
    "tenet_harness.messages",
    "tenet_harness.policy",
    "tenet_harness.redaction",
    "tenet_harness.runs",
    "tenet_harness.tools",
}
STRICT_FLAGS = {
    "disallow_any_generics",
    "disallow_incomplete_defs",
    "disallow_subclassing_any",
    "disallow_untyped_calls",
    "disallow_untyped_decorators",
    "disallow_untyped_defs",
    "extra_checks",
    "no_implicit_reexport",
    "strict_equality",
    "warn_return_any",
}


def _mypy() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["mypy"]


def _strict_override() -> dict:
    overrides = [o for o in _mypy().get("overrides", []) if o.get("disallow_untyped_defs")]
    assert len(overrides) == 1, "expected exactly one strict override block"
    return overrides[0]


def test_contract_modules_are_type_checked_strictly():
    if _mypy().get("strict"):
        return  # the whole package is strict
    assert CONTRACTS <= set(_strict_override()["module"])


def test_strict_override_enables_every_strict_flag():
    if _mypy().get("strict"):
        return
    override = _strict_override()
    assert {flag for flag in STRICT_FLAGS if override.get(flag) is True} == STRICT_FLAGS


def test_strict_modules_exist():
    if _mypy().get("strict"):
        return
    for module in _strict_override()["module"]:
        relative = Path("src", *module.split("."))
        assert (ROOT / relative.with_suffix(".py")).exists() or (ROOT / relative / "__init__.py").exists(), (
            module
        )
