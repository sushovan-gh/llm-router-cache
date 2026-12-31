"""Generate tables and charts only from saved benchmark CSV files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from llm_router_cache.config import RTX_4090_HOURLY_USD  # noqa: E402
from llm_router_cache.metrics import pareto_flags  # noqa: E402
from llm_router_cache.models import write_csv  # noqa: E402

NUMERIC = (
    "accuracy",
    "easy_accuracy",
    "hard_accuracy",
    "routed_to_big_pct",
    "latency_mean_s",
    "latency_p50_s",
    "latency_p95_s",
    "throughput_requests_s",
    "cache_hit_rate",
    "false_hit_rate",
    "false_hit_per_request",
    "cost_per_1m_requests_usd",
    "output_tokens",
    "llm_calls",
    "cache_threshold",
)


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read saved results and convert numeric columns while preserving missing values."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    converted: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = dict(row)
        for key in NUMERIC:
            if key in row:
                item[key] = float(row[key]) if row[key] != "" else None
        converted.append(item)
    return converted


def pct(value: Any) -> str:
    """Show undefined rates as dashes rather than misleading zeros."""
    return "—" if value is None else f"{100 * float(value):.1f}%"


def label(row: dict[str, Any]) -> str:
    """Create a compact label for a routing or caching configuration."""
    if row["cache_mode"] == "disabled":
        return str(row["router"])
    suffix = f" {row['cache_threshold']:.2f}" if row.get("cache_threshold") is not None else ""
    return f"{row['router']} + {row['cache_mode']}{suffix}"


def make_report(output: Path) -> None:
    """Write Markdown and PNG artifacts from the experiment summaries."""
    rows = read_rows(output / "summary.csv")
    random_rows = read_rows(output / "random_sweep.csv")
    routing = [r for r in rows if r["experiment"] == "routing"]
    cache = [r for r in rows if r["experiment"] == "cache"]
    combined = [r for r in rows if r["experiment"] in {"combined_no_cache", "combined"}]
    points = routing + combined

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        [r["latency_mean_s"] for r in random_rows],
        [100 * r["accuracy"] for r in random_rows],
        color="lightgray",
        label="Random router, multiple seeds",
        s=25,
    )
    for experiment, marker in (
        ("routing", "o"),
        ("combined_no_cache", "^"),
        ("combined", "s"),
    ):
        group = [r for r in rows if r["experiment"] == experiment]
        ax.scatter(
            [r["latency_mean_s"] for r in group],
            [100 * r["accuracy"] for r in group],
            marker=marker,
            label={
                "routing": "Routing workload",
                "combined_no_cache": "Cache stream, no cache",
                "combined": "Cache stream, calibrated cache",
            }[experiment],
        )
    frontier = sorted(
        [r for r, flag in zip(routing, pareto_flags(routing), strict=True) if flag],
        key=lambda r: r["latency_mean_s"],
    )
    ax.plot(
        [r["latency_mean_s"] for r in frontier],
        [100 * r["accuracy"] for r in frontier],
        linestyle="--",
        color="tab:blue",
        alpha=0.6,
        label="Routing Pareto frontier",
    )
    for row in routing:
        ax.annotate(
            str(row["router"]),
            (row["latency_mean_s"], 100 * row["accuracy"]),
            xytext={
                "always_big": (-4, 9),
                "random": (-8, 12),
                "self_confidence": (5, -13),
                "knn": (5, -13),
            }.get(str(row["router"]), (4, 4)),
            ha="right" if row["router"] == "always_big" else "left",
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_xlim(right=43)
    ax.set_xlabel("Mean latency per request (seconds, CPU)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs. latency")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "accuracy_vs_latency.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for mode, title in (("semantic", "Semantic"), ("guarded", "Semantic + number guard")):
        group = [r for r in cache if r["cache_mode"] == mode]
        x = [r["cache_threshold"] for r in group]
        ax.plot(
            x, [100 * r["cache_hit_rate"] for r in group], marker="o", label=f"{title}: hit rate"
        )
        ax.plot(
            x,
            [100 * r["false_hit_per_request"] for r in group],
            marker="x",
            linestyle="--",
            label=f"{title}: false hits / requests",
        )
    ax.set_xlabel("Cosine similarity threshold")
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 102)
    ax.set_title("Cache threshold sweep with the big model")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "cache_thresholds.png", dpi=150)
    plt.close(fig)

    pareto_rows: list[dict[str, Any]] = []
    for experiment in ("routing", "combined_no_cache", "combined"):
        group = [r for r in points if r["experiment"] == experiment]
        for row, flag in zip(group, pareto_flags(group), strict=True):
            pareto_rows.append(
                {
                    "experiment": experiment,
                    "configuration": label(row),
                    "accuracy": row["accuracy"],
                    "latency_mean_s": row["latency_mean_s"],
                    "pareto_within_experiment": int(flag),
                }
            )
    write_csv(output / "pareto.csv", pareto_rows)

    fitted = json.loads((output / "calibration.json").read_text(encoding="utf-8"))
    cache_description = str(fitted["cache_mode"])
    if fitted["cache_threshold"] is not None:
        cache_description += f" (threshold {fitted['cache_threshold']})"
    lines = [
        "# Results",
        "",
        "Latencies are reconstructed from measured local CPU calls. "
        "The optional live audit is stored separately.",
        "",
        f"Router selected on calibration: **{fitted['selected_router']}**. "
        f"Cache selected on calibration: **{cache_description}**.",
        "",
        f"Estimated cost applies {RTX_4090_HOURLY_USD:.2f} USD/hour to CPU-measured throughput; "
        "it is not a measurement on an RTX 4090.",
        "",
    ]
    for title, group in (
        ("Routing on held-out questions", routing),
        ("Cache threshold sweep", cache),
        ("Combined routing and caching", combined),
    ):
        lines.extend(
            [
                f"## {title}",
                "",
                "| Configuration | Accuracy | Big model | p50 (s) | p95 (s) | Requests/s | "
                "Output tokens | Cache hits | False hits / hits | Cost / 1M requests |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in group:
            cost = r["cost_per_1m_requests_usd"]
            cost_text = "—" if cost is None else "$" + format(cost, ",.2f")
            lines.append(
                f"| {label(r)} | {pct(r['accuracy'])} | {r['routed_to_big_pct']:.1f}% | "
                f"{r['latency_p50_s']:.2f} | {r['latency_p95_s']:.2f} | "
                f"{r['throughput_requests_s']:.4f} | {int(r['output_tokens'])} | "
                f"{pct(r['cache_hit_rate'])} | {pct(r['false_hit_rate'])} | {cost_text} |"
            )
        lines.append("")
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
