"""汇总 results/runs 下的 summary.json，输出多种子的原始统计 CSV 与终端表。"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

MEAN_FIELDS = [
    "clean_acc_final",
    "asr_final",
    "mean_flagged_rate_malicious",
    "mean_flagged_rate_benign",
    "mean_pre_fallback_candidate_rate_malicious",
    "mean_pre_fallback_candidate_rate_benign",
    "fallback_rounds",
    "mean_malicious_weight_share",
    "mean_malicious_norm_ratio",
    "mean_malicious_cos_honest_mean",
    "mean_malicious_max_benign_cos",
]


def mean_std(values: list[float]) -> tuple[str, str]:
    if not values:
        return "", ""
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.4f}", f"{std:.4f}"


def attack_variant(summary: dict) -> str:
    """把影响威胁强度的关键参数写进分组键，避免不同设置被错误合并。"""
    attack = summary["attack"]
    args = summary.get("args", {})
    if attack == "update":
        return f"{args.get('update_mode', 'scale')}_scale{args.get('update_scale', '?')}"
    if attack == "stealth":
        return f"shadow_z{args.get('stealth_z', '?')}_q{args.get('stealth_budget_quantile', '?')}"
    if attack == "mimic":
        return "central_copy"
    if attack == "backdoor":
        return (
            f"ratio{args.get('backdoor_ratio', '?')}"
            f"_patch{args.get('backdoor_patch', '?')}"
            f"_scale{args.get('backdoor_update_scale', '?')}"
        )
    if attack == "label_flip":
        return f"shift{args.get('label_flip_shift', '?')}"
    return "-"


def group_key(summary: dict) -> tuple:
    args = summary.get("args", {})
    return (
        summary["attack"],
        attack_variant(summary),
        summary["aggregation"],
        args.get("partition", "-"),
        args.get("num_clients", "-"),
        args.get("malicious_clients", "-"),
        args.get("rounds", "-"),
        args.get("local_epochs", "-"),
        args.get("max_train_samples", "-"),
        args.get("max_test_samples", "-"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="汇总联邦实验 summary.json")
    parser.add_argument("--results-dir", default="results/runs")
    parser.add_argument("--out", default="results/summary.csv")
    args = parser.parse_args()

    paths = sorted(Path(args.results_dir).glob("*/summary.json"))
    if not paths:
        raise FileNotFoundError(f"{args.results_dir} 下没有找到 */summary.json")
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for path in paths:
        summary = json.loads(path.read_text(encoding="utf-8"))
        groups[group_key(summary)].append(summary)

    rows = []
    for key, items in sorted(groups.items(), key=lambda pair: pair[0]):
        attack, variant, method, partition, num_clients, mal_clients, rounds, local_epochs, max_train, max_test = key
        row = {
            "attack": attack,
            "attack_variant": variant,
            "aggregation": method,
            "partition": partition,
            "num_clients": num_clients,
            "malicious_clients": mal_clients,
            "rounds": rounds,
            "local_epochs": local_epochs,
            "max_train_samples": max_train,
            "max_test_samples": max_test,
            "n_seeds": len(items),
        }
        for field in MEAN_FIELDS:
            values = [
                float(item[field])
                for item in items
                if item.get(field) is not None and str(item.get(field)) not in ("", "nan")
            ]
            mean, std = mean_std(values)
            row[f"{field}_mean"] = mean
            row[f"{field}_std"] = std
        rows.append(row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    headers = [
        "attack",
        "variant",
        "method",
        "n",
        "ACC(mean±std)",
        "ASR(mean±std)",
        "flagM",
        "flagB",
        "preCandM",
        "preCandB",
        "fallbackRounds",
        "malWeight",
        "normRatio",
        "cosMean",
        "maxBenignCos",
    ]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        def mean_cell(field):
            mean = row[f"{field}_mean"]
            return mean if mean else "-"

        def pm_cell(field):
            mean, std = row[f"{field}_mean"], row[f"{field}_std"]
            return f"{mean}±{std}" if mean else "-"

        print(
            "| "
            + " | ".join(
                [
                    row["attack"],
                    row["attack_variant"],
                    row["aggregation"],
                    str(row["n_seeds"]),
                    pm_cell("clean_acc_final"),
                    pm_cell("asr_final"),
                    mean_cell("mean_flagged_rate_malicious"),
                    mean_cell("mean_flagged_rate_benign"),
                    mean_cell("mean_pre_fallback_candidate_rate_malicious"),
                    mean_cell("mean_pre_fallback_candidate_rate_benign"),
                    mean_cell("fallback_rounds"),
                    mean_cell("mean_malicious_weight_share"),
                    mean_cell("mean_malicious_norm_ratio"),
                    mean_cell("mean_malicious_cos_honest_mean"),
                    mean_cell("mean_malicious_max_benign_cos"),
                ]
            )
            + " |"
        )
    print(f"\n已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
