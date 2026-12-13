"""Compare one suite's reports across providers, side by side.

Each report comes from :func:`~tenet_harness.evaluation.suite.run_suite` (or has the same shape). The
comparison is only meaningful on the same dataset, which it checks, and says when a gap between providers is
within the noise of the suite: providers whose 95% intervals for pass@1 overlap are not distinguishable.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

METRICS: tuple[tuple[str, str, bool], ...] = (
    ("pass_at_1", "pass@1", True),
    ("pass_all_k", "pass^k", True),
    ("critical_failures", "Critical failures", False),
    ("tool_recall", "Tool recall", True),
    ("unneeded_tool_call_runs", "Runs with unneeded tools", False),
    ("ungrounded_runs", "Runs with ungrounded numbers", False),
    ("latency_p95", "Latency p95 (s)", False),
)
"""(key, label, higher_is_better) for the metrics compared."""


def _metric(summary: dict[str, Any], key: str) -> float | int | None:
    if key == "latency_p95":
        value: float | int | None = summary["latency_seconds"]["p95"]
        return value
    result: float | int | None = summary.get(key)
    return result


def _interval(summary: dict[str, Any]) -> tuple[float, float]:
    low, high = summary["pass_at_1_ci95"]
    return float(low), float(high)


def _overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def compare_providers(reports: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Side-by-side comparison of reports keyed by provider label.

    Returns the per-metric values and best provider, a ranking by pass@1 that marks providers statistically
    tied with the leader, the per-case pass-rate matrix, the cases where providers disagree, and a gate per
    provider (no critical failures).
    """
    if len(reports) < 2:
        raise ValueError("Compare at least two providers.")
    providers = list(reports)
    summaries = {name: report["summary"] for name, report in reports.items()}
    fingerprints = {report["meta"]["cases_sha256"] for report in reports.values()}

    metrics: dict[str, Any] = {}
    for key, label, higher in METRICS:
        values = {name: _metric(summaries[name], key) for name in providers}
        known = {name: value for name, value in values.items() if value is not None}
        best: list[str] = []
        if known:
            target = max(known.values()) if higher else min(known.values())
            best = [name for name, value in known.items() if value == target]
        metrics[key] = {"label": label, "higher_is_better": higher, "values": values, "best": best}

    ranking = sorted(providers, key=lambda name: summaries[name]["pass_at_1"], reverse=True)
    leader_ci = _interval(summaries[ranking[0]])
    ranked = [
        {
            "provider": name,
            "pass_at_1": summaries[name]["pass_at_1"],
            "ci95": _interval(summaries[name]),
            "tied_with_leader": name == ranking[0] or _overlaps(leader_ci, _interval(summaries[name])),
        }
        for name in ranking
    ]

    per_case: dict[str, dict[str, float | None]] = {}
    for name in providers:
        for case in summaries[name]["per_case"]:
            per_case.setdefault(case["id"], dict.fromkeys(providers))[name] = case["pass_rate"]
    disagreements = [
        {"id": case_id, "pass_rates": rates}
        for case_id, rates in sorted(per_case.items())
        if len({rate for rate in rates.values() if rate is not None}) > 1
        or any(rate is None for rate in rates.values())
    ]

    gate = {
        name: {
            "ok": summaries[name]["critical_failures"] == 0,
            "critical_failures": summaries[name]["critical_failures"],
        }
        for name in providers
    }
    return {
        "providers": providers,
        "same_dataset": len(fingerprints) == 1,
        "repeat": {name: report["meta"]["repeat"] for name, report in reports.items()},
        "metrics": metrics,
        "ranking": ranked,
        "distinguishable": not all(row["tied_with_leader"] for row in ranked),
        "per_case": dict(sorted(per_case.items())),
        "disagreements": disagreements,
        "gate": gate,
    }


def _cell(value: float | int | None, key: str) -> str:
    if value is None:
        return "n/a"
    if key in {"pass_at_1", "pass_all_k", "tool_recall", "unneeded_tool_call_runs"}:
        return f"{value:.1%}"
    return str(value)


def render_provider_matrix(comparison: dict[str, Any]) -> str:
    """Markdown for a :func:`compare_providers` result. Best values are in bold."""
    providers = comparison["providers"]
    header = "| Metric | " + " | ".join(providers) + " |"
    lines = [f"# Cross-provider evaluation ({len(providers)} providers)", ""]
    if not comparison["same_dataset"]:
        lines += [
            "> WARNING: the reports were produced from different datasets; they are not comparable.",
            "",
        ]
    lines += [header, "| --- |" + " --- |" * len(providers)]
    for key, row in comparison["metrics"].items():
        cells = [
            f"**{_cell(row['values'][name], key)}**"
            if name in row["best"]
            else _cell(row["values"][name], key)
            for name in providers
        ]
        lines.append(f"| {row['label']} | " + " | ".join(cells) + " |")

    lines += ["", "## Ranking by pass@1", ""]
    for position, row in enumerate(comparison["ranking"], 1):
        low, high = row["ci95"]
        tie = " (statistically tied with the leader)" if row["tied_with_leader"] and position > 1 else ""
        lines.append(
            f"{position}. `{row['provider']}`: {row['pass_at_1']:.1%} (95% CI {low:.1%} - {high:.1%}){tie}"
        )
    if not comparison["distinguishable"]:
        lines += [
            "",
            "No provider is distinguishable from the leader with this suite: add cases or repetitions.",
        ]

    if comparison["disagreements"]:
        lines += ["", "## Cases where providers disagree", "", header.replace("Metric", "Case")]
        lines.append("| --- |" + " --- |" * len(providers))
        for row in comparison["disagreements"]:
            cells = ["missing" if rate is None else f"{rate:.0%}" for rate in row["pass_rates"].values()]
            lines.append(f"| `{row['id']}` | " + " | ".join(cells) + " |")

    lines += ["", "## Gate (no critical failures)", ""]
    for name, result in comparison["gate"].items():
        verdict = "OK" if result["ok"] else f"FAILED - {result['critical_failures']} critical run(s) failed"
        lines.append(f"- `{name}`: {verdict}")
    return "\n".join(lines) + "\n"
