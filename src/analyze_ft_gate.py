"""Summarise raw FedTrust gate-diagnostic runs into CSV tables (no plots).

The script only reads ``metrics.csv`` / ``diagnostics.csv`` / ``config.json``
written by ``src.train`` and writes derived CSV tables. It does not alter any
run directory or create a report/figure.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import re
import statistics

from .run_ft_gate import parse_condition


RUN_NAME_RE = re.compile(r"^(?P<condition>.+)_(?P<scenario>clean|z\d+(?:p\d+)?)_s(?P<seed>\d+)$")


def mean(values):
    values = list(values)
    return statistics.fmean(values) if values else None


def sample_std(values):
    values = list(values)
    return statistics.stdev(values) if len(values) > 1 else None


def mean_bool(rows, key):
    return mean(row[key] == "True" for row in rows) if rows else None


def mean_float(rows, key):
    return mean(float(row[key]) for row in rows) if rows else None


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def collect_run(run_dir: Path, out_root: Path) -> dict:
    name = run_dir.relative_to(out_root).as_posix()
    matched = RUN_NAME_RE.fullmatch(name)
    if not matched:
        raise ValueError(f"unexpected run directory name: {name}")
    condition_label = matched.group("condition")
    scenario = matched.group("scenario")
    seed = int(matched.group("seed"))
    condition = parse_condition(condition_label)

    import json

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("aggregation") != "fedtrust":
        raise ValueError(f"{name}: expected fedtrust aggregation, got {config.get('aggregation')}")
    if int(config.get("seed", -1)) != seed:
        raise ValueError(f"{name}: seed in config does not match directory name")
    if bool(config.get("ft_votes")) != condition.use_votes:
        raise ValueError(f"{name}: ft_votes does not match condition label")
    if not math.isclose(float(config.get("kd", float("nan"))), condition.kd):
        raise ValueError(f"{name}: kd does not match condition label")
    if condition.use_votes and not math.isclose(
        float(config.get("vote_cos_threshold", float("nan"))), condition.vote_cos_threshold
    ):
        raise ValueError(f"{name}: vote_cos_threshold does not match condition label")
    if config.get("ft_fallback", "top_half") != condition.fallback_policy:
        raise ValueError(f"{name}: ft_fallback does not match condition label")

    metric_rows = read_rows(run_dir / "metrics.csv")
    diag_rows = read_rows(run_dir / "diagnostics.csv")
    rounds = int(config["rounds"])
    if len(metric_rows) != rounds:
        raise ValueError(f"{name}: expected {rounds} metric rows, got {len(metric_rows)}")
    if len(diag_rows) != rounds * int(config["num_clients"]):
        raise ValueError(f"{name}: unexpected diagnostics row count")
    accuracies = [float(row["test_acc"]) * 100.0 for row in metric_rows]
    malicious = [row for row in diag_rows if row["is_malicious"] == "True"]
    benign = [row for row in diag_rows if row["is_malicious"] == "False"]
    by_round = defaultdict(list)
    for row in diag_rows:
        by_round[int(row["round"])].append(row)
    fallback_rounds = sum(any(row["fallback_used"] == "True" for row in rows) for rows in by_round.values())
    selected_mal = sum(row["in_candidates"] == "True" for row in malicious)
    selected_ben = sum(row["in_candidates"] == "True" for row in benign)
    return {
        "run_name": name,
        "condition": condition_label,
        "use_votes": condition.use_votes,
        "vote_cos_threshold": condition.vote_cos_threshold,
        "kd": condition.kd,
        "fallback_policy": condition.fallback_policy,
        "scenario": scenario,
        "seed": seed,
        "rounds": rounds,
        "final_acc_pct": accuracies[-1],
        "tail_acc_pct": mean(accuracies[-min(5, rounds):]),
        "fallback_rounds": fallback_rounds,
        "fallback_rate": fallback_rounds / rounds,
        "pre_candidate_mal_rate": mean_bool(malicious, "pre_fallback_candidate") if malicious else None,
        "pre_candidate_ben_rate": mean_bool(benign, "pre_fallback_candidate"),
        "selected_mal_rate": mean_bool(malicious, "in_candidates") if malicious else None,
        "selected_ben_rate": mean_bool(benign, "in_candidates"),
        "selected_mal_count": selected_mal,
        "selected_ben_count": selected_ben,
        "vote_ok_mal_rate": mean_bool(malicious, "vote_ok") if malicious else None,
        "vote_ok_ben_rate": mean_bool(benign, "vote_ok"),
        "distance_ok_mal_rate": mean_bool(malicious, "distance_ok") if malicious else None,
        "distance_ok_ben_rate": mean_bool(benign, "distance_ok"),
        "votes_mal_mean": mean_float(malicious, "votes") if malicious else None,
        "votes_mal_min": min((float(row["votes"]) for row in malicious), default=None),
        "votes_mal_max": max((float(row["votes"]) for row in malicious), default=None),
        "votes_ben_mean": mean_float(benign, "votes"),
        "votes_ben_min": min((float(row["votes"]) for row in benign), default=None),
        "votes_ben_max": max((float(row["votes"]) for row in benign), default=None),
        "consistency_mal_mean": mean_float(malicious, "consistency") if malicious else None,
        "consistency_ben_mean": mean_float(benign, "consistency"),
        "distance_mal_mean": mean_float(malicious, "distance") if malicious else None,
        "distance_ben_mean": mean_float(benign, "distance"),
        "malicious_weight_share": mean(
            sum(float(row["agg_weight"]) for row in rows if row["is_malicious"] == "True")
            for rows in by_round.values()
        ),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict], group_keys: list[str]) -> list[dict]:
    grouped = defaultdict(list)
    skip = set(group_keys) | {"run_name", "seed", "rounds"}
    for row in rows:
        grouped[tuple(row[key] for key in group_keys)].append(row)
    output = []
    for key, members in grouped.items():
        record = dict(zip(group_keys, key))
        record["n_seeds"] = len(members)
        for metric in members[0]:
            if metric in skip:
                continue
            values = [member[metric] for member in members if member[metric] is not None]
            record[f"{metric}_mean"] = mean(values)
            record[f"{metric}_std"] = sample_std(values)
        output.append(record)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="汇总 FedTrust 门控诊断的原始 CSV（不画图、不写报告）")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--out-dir", default="", help="默认写回 results-dir")
    args = parser.parse_args()
    root = Path(args.results_dir).resolve()
    out = Path(args.out_dir).resolve() if args.out_dir else root
    out.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted(path.parent for path in root.glob("*/summary.json"))
    if not run_dirs:
        raise SystemExit(f"no completed runs under {root}")
    run_level = [collect_run(path, root) for path in run_dirs]
    write_csv(out / "run_level.csv", run_level)
    group_keys = ["condition", "use_votes", "vote_cos_threshold", "kd", "fallback_policy", "scenario"]
    write_csv(out / "aggregate.csv", aggregate(run_level, group_keys))

    clean_by_key = {(row["condition"], row["seed"]): row for row in run_level if row["scenario"] == "clean"}
    paired = []
    for row in run_level:
        if row["scenario"] == "clean":
            continue
        baseline = clean_by_key.get((row["condition"], row["seed"]))
        if baseline is None:
            continue
        paired.append(
            {
                "condition": row["condition"],
                "scenario": row["scenario"],
                "seed": row["seed"],
                "clean_final_acc_pct": baseline["final_acc_pct"],
                "attacked_final_acc_pct": row["final_acc_pct"],
                "delta_final_pp": row["final_acc_pct"] - baseline["final_acc_pct"],
                "clean_tail_acc_pct": baseline["tail_acc_pct"],
                "attacked_tail_acc_pct": row["tail_acc_pct"],
                "delta_tail_pp": row["tail_acc_pct"] - baseline["tail_acc_pct"],
            }
        )
    if paired:
        write_csv(out / "paired_deltas.csv", paired)
        write_csv(out / "paired_aggregate.csv", aggregate(paired, ["condition", "scenario"]))
    print(f"runs={len(run_level)} paired={len(paired)} out={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
