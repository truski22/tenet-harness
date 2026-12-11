"""Guards on the typing configuration: the package is type-checked strictly, with no way back."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Flags that `strict = true` turns on; an override setting any of them to false would quietly relax the gate.
STRICT_FLAGS = {
    "check_untyped_defs",
    "disallow_any_generics",
    "disallow_incomplete_defs",
    "disallow_subclassing_any",
    "disallow_untyped_calls",
    "disallow_untyped_decorators",
    "disallow_untyped_defs",
    "extra_checks",
    "no_implicit_reexport",
    "strict_equality",
    "warn_redundant_casts",
    "warn_return_any",
    "warn_unused_configs",
    "warn_unused_ignores",
}


def _mypy() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["mypy"]


def test_package_is_type_checked_strictly():
    config = _mypy()
    assert config.get("strict") is True
    assert not any(config.get(flag) is False for flag in STRICT_FLAGS)


def test_no_override_relaxes_the_package():
    for override in _mypy().get("overrides", []):
        modules = override["module"] if isinstance(override["module"], list) else [override["module"]]
        if not any(module.startswith("tenet_harness") for module in modules):
            continue  # third-party stubs may be configured freely
        assert not override.get("ignore_errors"), modules
        relaxed = {flag for flag in STRICT_FLAGS if override.get(flag) is False}
        assert not relaxed, (modules, relaxed)
