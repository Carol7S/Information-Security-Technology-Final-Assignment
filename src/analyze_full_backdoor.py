"""Validate the full-data backdoor replication across seeds 0, 1 and 2.

Seed 0 came from the earlier single-seed full-data anchor.  Seeds 1 and 2 are
new runs with both backdoor attacks and their matched clean controls.  Every
run uses all 50,000 CIFAR-10 training images and 10,000 test images.  This
script only audits raw artifacts and writes CSV tables; it creates no figures
or report documents.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

from .analyze_full_anchor import METHODS, check_protocol, read_json, write_csv


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
ATTACKS = ("none", "backdoor")


def load_runs(anchor_dir: Path, followup_dir: Path) -> list[dict]:
    """Load and strictly validate the 30 expected full-data runs."""
    runs: list[dict] = []
    for seed in SEEDS:
        source = anchor_dir if seed == 0 else followup_dir
        for attack in ATTACKS:
            for method in METHODS:
                name = f"{attack}_{method}_s{seed}"
                run_dir = source / name
                summary_path = run_dir / "summary.json"
                config_path = run_dir / "config.json"
                metrics_path = run_dir / "metrics.csv"
                missing = [
                    p for p in (summary_path, config_path, metrics_path) if not p.exists()
                ]
                if missing:
                    raise FileNotFoundError(
                        f"{name}: missing {', '.join(p.name for p in missing)} under {source}"
                    )
                run = read_json(summary_path)
                config = read_json(config_path)
                if run["run_name"] != name:
                    raise ValueError(f"{name}: summary run_name is {run['run_name']!r}")
                check_protocol(run, config, attack=attack, method=method, seed=seed)

                with metrics_path.open(encoding="utf-8-sig", newline="") as handle:
                    rows = list(csv.DictReader(handle))
                if [int(row["round"]) for row in rows] != list(range(1, 21)):
                    raise ValueError(f"{name}: metrics.csv must contain rounds 1..20")
                acc = [float(row["test_acc"]) for row in rows]
                if not all(math.isfinite(value) for value in acc):
                    raise ValueError(f"{name}: non-finite round accuracy")
                if not math.isfinite(run["clean_acc_final"]):
                    raise ValueError(f"{name}: non-finite final accuracy")
                if abs(acc[-1] - run["clean_acc_final"]) > 1e-12:
                    raise ValueError(f"{name}: final CSV accuracy does not match summary")

                if attack == "backdoor":
                    asr = [float(row["asr"]) for row in rows]
                    if not all(math.isfinite(value) for value in asr):
                        raise ValueError(f"{name}: non-finite round ASR")
                    if run["asr_final"] is None or abs(asr[-1] - run["asr_final"]) > 1e-12:
                        raise ValueError(f"{name}: final CSV ASR does not match summary")
                elif run["asr_final"] is not None:
                    raise ValueError(f"{name}: ASR should be empty for a clean run")

                run["_dir"] = run_dir
                runs.append(run)
    if len(runs) != len(SEEDS) * len(ATTACKS) * len(METHODS):
        raise ValueError(f"expected 30 unique runs, found {len(runs)}")
    return runs


def paired_rows(
    runs: list[dict], *, attacks: tuple[str, ...] = ATTACKS, seeds: tuple[int, ...] = SEEDS
) -> list[dict]:
    """Pair each run with its same-seed, same-method clean control."""
    indexed = {(run["attack"], run["aggregation"], run["seed"]): run for run in runs}
    per_seed: list[dict] = []
    for attack in attacks:
        for method in METHODS:
            for seed in seeds:
                run = indexed[(attack, method, seed)]
                clean = indexed[("none", method, seed)]
                delta = run["clean_acc_final"] - clean["clean_acc_final"]
                per_seed.append(
                    {
                        "attack": attack,
                        "method": method,
                        "seed": seed,
                        "clean_baseline_acc": clean["clean_acc_final"],
                        "clean_acc": run["clean_acc_final"],
                        "delta_acc_vs_clean_pp": 100.0 * delta,
                        "asr": run["asr_final"] if attack == "backdoor" else "",
                        "fallback_rounds": run["fallback_rounds"],
                        "pre_fallback_candidate_rate_malicious": run[
                            "mean_pre_fallback_candidate_rate_malicious"
                        ],
                        "pre_fallback_candidate_rate_benign": run[
                            "mean_pre_fallback_candidate_rate_benign"
                        ],
                        "flagged_rate_malicious": run["mean_flagged_rate_malicious"],
                        "flagged_rate_benign": run["mean_flagged_rate_benign"],
                        "malicious_weight_share": run["mean_malicious_weight_share"],
                        "malicious_norm_ratio": run["mean_malicious_norm_ratio"],
                        "malicious_cos_honest_mean": run["mean_malicious_cos_honest_mean"],
                        "malicious_max_benign_cos": run[
                            "mean_malicious_max_benign_cos"
                        ],
                        "duration_sec": run["duration_sec"],
                        "run_dir": str(run["_dir"]),
                    }
                )
    return per_seed


def _sample_std(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def aggregate_rows(
    per_seed: list[dict], *, attacks: tuple[str, ...] = ATTACKS, seeds: tuple[int, ...] = SEEDS
) -> list[dict]:
    """Summarize the replicates per attack/method pair."""
    aggregate: list[dict] = []
    for attack in attacks:
        for method in METHODS:
            rows = [
                row
                for row in per_seed
                if row["attack"] == attack and row["method"] == method
            ]
            if sorted(row["seed"] for row in rows) != list(seeds):
                raise ValueError(f"{attack}/{method}: missing or duplicate seed rows")

            clean_acc = [row["clean_acc"] for row in rows]
            baseline_acc = [row["clean_baseline_acc"] for row in rows]
            delta = [row["delta_acc_vs_clean_pp"] for row in rows]
            item: dict = {
                "attack": attack,
                "method": method,
                "n_seeds": len(rows),
                "clean_acc_mean": mean(clean_acc),
                "clean_acc_std": _sample_std(clean_acc),
                "paired_baseline_acc_mean": mean(baseline_acc),
                "paired_baseline_acc_std": _sample_std(baseline_acc),
                "delta_acc_mean_pp": mean(delta),
                "delta_acc_std_pp": _sample_std(delta),
            }
            if attack == "backdoor":
                asr = [row["asr"] for row in rows]
                item.update(
                    {
                        "asr_mean": mean(asr),
                        "asr_std": _sample_std(asr),
                        "asr_min": min(asr),
                        "asr_max": max(asr),
                    }
                )
            else:
                item.update({"asr_mean": "", "asr_std": "", "asr_min": "", "asr_max": ""})

            for field, prefix in (
                ("fallback_rounds", "fallback_rounds"),
                ("pre_fallback_candidate_rate_malicious", "pre_candidate_mal"),
                ("pre_fallback_candidate_rate_benign", "pre_candidate_ben"),
                ("flagged_rate_malicious", "flagged_mal"),
                ("flagged_rate_benign", "flagged_ben"),
                ("malicious_weight_share", "malicious_weight_share"),
                ("malicious_norm_ratio", "malicious_norm_ratio"),
                ("malicious_cos_honest_mean", "malicious_cos_honest_mean"),
                ("malicious_max_benign_cos", "malicious_max_benign_cos"),
            ):
                values = [
                    float(row[field]) for row in rows if row[field] not in (None, "")
                ]
                item[f"{prefix}_mean"] = mean(values) if values else ""
                item[f"{prefix}_min"] = min(values) if values else ""
                item[f"{prefix}_max"] = max(values) if values else ""
                item[f"{prefix}_valid_seeds"] = len(values)
            aggregate.append(item)
    return aggregate


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--anchor-dir", type=Path, default=ROOT / "results" / "a_full_anchor"
    )
    parser.add_argument(
        "--followup-dir", type=Path, default=ROOT / "results" / "a_full_backdoor"
    )
    args = parser.parse_args(argv)

    runs = load_runs(args.anchor_dir, args.followup_dir)
    per_seed = paired_rows(runs)
    aggregate = aggregate_rows(per_seed)
    write_csv(args.followup_dir / "per_seed_n3.csv", per_seed)
    write_csv(args.followup_dir / "aggregate_n3.csv", aggregate)

    print(
        "VALIDATED: 30 full-data runs = 5 aggregators x seeds 0,1,2 x "
        "{clean, backdoor}; 50,000 train / 10,000 test images; 20 rounds"
    )
    print(
        "\nattack     method        n  ACC mean±sd       ΔACC pp mean±sd    "
        "ASR mean±sd [min,max]"
    )
    for row in aggregate:
        if row["attack"] != "backdoor":
            continue
        print(
            f"{row['attack']:<10} {row['method']:<13} {row['n_seeds']:>2}  "
            f"{100 * row['clean_acc_mean']:6.2f}±{100 * row['clean_acc_std']:5.2f}   "
            f"{row['delta_acc_mean_pp']:+7.2f}±{row['delta_acc_std_pp']:5.2f}      "
            f"{100 * row['asr_mean']:5.2f}±{100 * row['asr_std']:5.2f} "
            f"[{100 * row['asr_min']:.2f},{100 * row['asr_max']:.2f}]"
        )
    print("\nClean controls:")
    for row in aggregate:
        if row["attack"] == "none":
            print(
                f"{row['method']:<13} ACC {100 * row['clean_acc_mean']:6.2f}%"
                f" ± {100 * row['clean_acc_std']:5.2f}"
            )
    print(
        f"\nwrote {args.followup_dir / 'per_seed_n3.csv'} and "
        f"{args.followup_dir / 'aggregate_n3.csv'}"
    )


if __name__ == "__main__":
    main()
