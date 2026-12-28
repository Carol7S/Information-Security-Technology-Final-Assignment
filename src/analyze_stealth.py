"""Pair stealth runs with same-method, same-seed clean runs.

Each input directory is searched recursively for summary.json. The output is
raw per-run paired deltas plus a compact aggregate CSV; this script does not
draw figures or write a report.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


METRICS = (
    "flagged_malicious",
    "pre_fallback_candidate_malicious",
    "fallback_rounds",
    "malicious_weight_share",
    "malicious_norm_ratio",
    "malicious_cos_honest_mean",
    "malicious_max_benign_cos",
)


def load_summaries(root: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(root.glob("**/summary.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        record["_path"] = str(path)
        records.append(record)
    return records


def mean_sd(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else None
    return mean, sd


def read_test_accuracies(record: dict[str, Any]) -> list[float]:
    """Read per-round test accuracy from the run's raw metrics.csv."""
    metrics_path = Path(record["_path"]).with_name("metrics.csv")
    with metrics_path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [float(row["test_acc"]) for row in csv.DictReader(handle)]


def fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def analyze(
    attacks_dir: Path, clean_dir: Path, out_path: Path, trailing_rounds: int = 5
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    clean = {}
    for record in load_summaries(clean_dir):
        if record["attack"] == "none":
            clean[(record["aggregation"], record["seed"])] = record

    rows: list[dict[str, Any]] = []
    for record in load_summaries(attacks_dir):
        if record["attack"] != "stealth":
            continue
        key = (record["aggregation"], record["seed"])
        if key not in clean:
            raise KeyError(
                f"No clean baseline for method={key[0]!r}, seed={key[1]!r} "
                f"under {clean_dir}"
            )
        baseline = clean[key]
        args = record.get("args", {})
        acc = record["clean_acc_final"]
        clean_acc = baseline["clean_acc_final"]
        accuracies = read_test_accuracies(record)
        clean_accuracies = read_test_accuracies(baseline)
        tail_window = min(trailing_rounds, len(accuracies), len(clean_accuracies))
        if tail_window < 1:
            raise ValueError(f"{record['run_name']} 没有可用于尾部均值的逐轮指标")
        tail = accuracies[-tail_window:]
        clean_tail = clean_accuracies[-tail_window:]
        tail_mean = statistics.fmean(tail)
        clean_tail_mean = statistics.fmean(clean_tail)
        tail_sd = statistics.stdev(tail) if len(tail) > 1 else None
        clean_tail_sd = statistics.stdev(clean_tail) if len(clean_tail) > 1 else None
        row: dict[str, Any] = {
            "run_name": record["run_name"],
            "method": record["aggregation"],
            "seed": record["seed"],
            "z": args.get("stealth_z"),
            "budget_quantile": args.get("stealth_budget_quantile"),
            "acc": acc,
            "clean_acc": clean_acc,
            "delta_pp": (acc - clean_acc) * 100.0,
            "trailing_rounds": tail_window,
            "trailing_acc": tail_mean,
            "trailing_acc_sd": tail_sd,
            "clean_trailing_acc": clean_tail_mean,
            "clean_trailing_acc_sd": clean_tail_sd,
            "delta_trailing_pp": (tail_mean - clean_tail_mean) * 100.0,
            "asr": record.get("asr_final"),
            "flagged_malicious": record.get("mean_flagged_rate_malicious"),
            "flagged_benign": record.get("mean_flagged_rate_benign"),
            "pre_fallback_candidate_malicious": record.get(
                "mean_pre_fallback_candidate_rate_malicious"
            ),
            "pre_fallback_candidate_benign": record.get(
                "mean_pre_fallback_candidate_rate_benign"
            ),
            "fallback_rounds": record.get("fallback_rounds"),
            "malicious_weight_share": record.get(
                "mean_malicious_weight_share"
            ),
            "malicious_norm_ratio": record.get(
                "mean_malicious_norm_ratio"
            ),
            "malicious_cos_honest_mean": record.get(
                "mean_malicious_cos_honest_mean"
            ),
            "malicious_max_benign_cos": record.get(
                "mean_malicious_max_benign_cos"
            ),
            "summary_path": record["_path"],
        }
        rows.append(row)

    rows.sort(key=lambda row: (row["method"], row["z"], row["seed"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["z"])].append(row)

    summaries: list[dict[str, Any]] = []
    for (method, z), group in sorted(grouped.items()):
        acc_mean, acc_sd = mean_sd([row["acc"] * 100 for row in group])
        delta_mean, delta_sd = mean_sd([row["delta_pp"] for row in group])
        tail_mean, tail_sd = mean_sd([row["trailing_acc"] * 100 for row in group])
        tail_delta_mean, tail_delta_sd = mean_sd(
            [row["delta_trailing_pp"] for row in group]
        )
        summary: dict[str, Any] = {
            "method": method,
            "z": z,
            "budget_quantile": group[0]["budget_quantile"],
            "n_seeds": len(group),
            "acc_mean_pct": acc_mean,
            "acc_sd_pct": acc_sd,
            "delta_mean_pp": delta_mean,
            "delta_sd_pp": delta_sd,
            "trailing_acc_mean_pct": tail_mean,
            "trailing_acc_sd_pct": tail_sd,
            "trailing_delta_mean_pp": tail_delta_mean,
            "trailing_delta_sd_pp": tail_delta_sd,
        }
        for metric in METRICS:
            metric_mean, metric_sd = mean_sd(
                [row[metric] for row in group if row[metric] is not None]
            )
            summary[f"{metric}_mean"] = metric_mean
            summary[f"{metric}_sd"] = metric_sd
        summaries.append(summary)

    summary_path = out_path.with_name(out_path.stem + "_aggregate.csv")
    with summary_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return rows, summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按 method + seed 与 clean summary 配对，输出原始ΔACC CSV"
    )
    parser.add_argument("--attacks-dir", required=True, type=Path)
    parser.add_argument(
        "--clean-dir",
        type=Path,
        default=None,
        help="干净结果目录；省略时与 --attacks-dir 相同",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="逐运行 CSV；默认 <attacks-dir>/paired_deltas.csv",
    )
    parser.add_argument(
        "--trailing-rounds",
        type=int,
        default=5,
        help="末尾多少轮的测试精度取均值，用于降低单轮波动；默认 5",
    )
    args = parser.parse_args()
    if args.trailing_rounds < 1:
        parser.error("--trailing-rounds 必须 >= 1")
    if args.clean_dir is None:
        args.clean_dir = args.attacks_dir
    if args.out is None:
        args.out = args.attacks_dir / "paired_deltas.csv"
    return args


def main() -> int:
    args = parse_args()
    rows, summaries = analyze(
        args.attacks_dir, args.clean_dir, args.out, args.trailing_rounds
    )
    if not rows:
        raise SystemExit("没有找到 stealth summary.json")
    print(
        "| method | z | n | final ACC% | final Δ(pp) | tail ACC% | tail Δ(pp) | "
        "flaggedM | preCandM | fallbackRounds | maliciousWeight |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in summaries:
        z = float(row["z"])
        print(
            f"| {row['method']} | {z:g} | {row['n_seeds']} | "
            f"{fmt(row['acc_mean_pct'], 2)}±{fmt(row['acc_sd_pct'], 2)} | "
            f"{row['delta_mean_pp']:+.2f}±{fmt(row['delta_sd_pp'], 2)} | "
            f"{fmt(row['trailing_acc_mean_pct'], 2)}±{fmt(row['trailing_acc_sd_pct'], 2)} | "
            f"{row['trailing_delta_mean_pp']:+.2f}±{fmt(row['trailing_delta_sd_pp'], 2)} | "
            f"{fmt(row['flagged_malicious_mean'])} | "
            f"{fmt(row['pre_fallback_candidate_malicious_mean'])} | "
            f"{fmt(row['fallback_rounds_mean'], 2)} | "
            f"{fmt(row['malicious_weight_share_mean'])} |"
        )
    print(f"\n逐运行配对结果：{args.out.resolve()}")
    print(
        "分组统计："
        f"{args.out.with_name(args.out.stem + '_aggregate.csv').resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
