"""Audit the classic-attack matrix and pair it with clean controls.

This script only reads run artefacts and writes CSV tables.  It does not draw
figures or produce a report.  FedTrust and Multi-Krum have five existing clean
seeds; their three seeds shared with the attack matrix are used for paired
deltas, while all available clean seeds are also recorded for reference.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


ATTACKS = ("label_flip", "update", "backdoor")
METHODS = ("fedavg", "median", "trimmed_mean", "multi_krum", "fedtrust")
SEEDS = (0, 1, 2)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else float("nan")


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def check_protocol(
    run: dict, *, aggregation: str | None = None, malicious_clients: int = 2
) -> None:
    args = run["args"]
    expected = {
        "dataset": "cifar10",
        "partition": "dirichlet",
        "num_clients": 8,
        "malicious_clients": malicious_clients,
        "rounds": 20,
        "local_epochs": 1,
        "max_train_samples": 12000,
        "max_test_samples": 2000,
    }
    for key, value in expected.items():
        if args[key] != value:
            raise ValueError(f"{run['run_name']}: {key}={args[key]!r}, expected {value!r}")
    if aggregation is not None and run["aggregation"] != aggregation:
        raise ValueError(f"{run['run_name']}: aggregation={run['aggregation']!r}")
    if run["aggregation"] == "fedtrust" and not (
        args["ft_fallback"] == "all" and args["kd"] == 2.5
    ):
        raise ValueError(f"{run['run_name']}: unexpected FedTrust configuration")


def load_attack_runs(results_dir: Path) -> list[dict]:
    runs: list[dict] = []
    for summary_path in sorted(results_dir.glob("*/summary.json")):
        run = read_json(summary_path)
        run["_dir"] = summary_path.parent
        runs.append(run)

    expected = {
        (attack, method, seed)
        for attack in ATTACKS
        for method in METHODS
        for seed in SEEDS
    }
    actual = {(r["attack"], r["aggregation"], r["seed"]) for r in runs}
    if len(runs) != len(expected) or actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"Expected {len(expected)} unique attack runs, found {len(runs)}; "
            f"missing={missing}, extra={extra}"
        )
    for run in runs:
        check_protocol(run)
        with (run["_dir"] / "metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if [int(row["round"]) for row in rows] != list(range(1, 21)):
            raise ValueError(f"{run['run_name']}: metrics.csv is not rounds 1..20")
        if not all(math.isfinite(float(row["test_acc"])) for row in rows):
            raise ValueError(f"{run['run_name']}: non-finite test accuracy")
        if not math.isfinite(run["clean_acc_final"]):
            raise ValueError(f"{run['run_name']}: non-finite final clean accuracy")
        if run["attack"] == "backdoor":
            if run["asr_final"] is None or not math.isfinite(run["asr_final"]):
                raise ValueError(f"{run['run_name']}: missing backdoor ASR")
        elif run["asr_final"] is not None:
            raise ValueError(f"{run['run_name']}: ASR should be null for a non-backdoor attack")
    return runs


def load_clean_controls(results_dir: Path) -> tuple[dict[tuple[str, int], dict], dict]:
    results_root = results_dir.resolve().parent
    dirs = {
        "fedavg": results_root / "a_long_otherbaselines",
        "median": results_root / "a_long_otherbaselines",
        "trimmed_mean": results_root / "a_long_otherbaselines",
        "multi_krum": results_root / "a_long_krum",
        "fedtrust": results_root / "a_ft_gate_fallback",
    }
    baselines: dict[tuple[str, int], dict] = {}
    for method in METHODS:
        for seed in range(5):
            if method == "fedtrust":
                run_dir = dirs[method] / f"votes0p5_kd2p5_fball_clean_s{seed}"
            else:
                run_dir = dirs[method] / f"s{seed}_none_{method}"
            summary_path = run_dir / "summary.json"
            if not summary_path.exists():
                continue
            run = read_json(summary_path)
            check_protocol(run, aggregation=method, malicious_clients=0)
            if run["attack"] != "none" or run["seed"] != seed:
                raise ValueError(f"{summary_path}: unexpected clean-control metadata")
            run["_dir"] = run_dir
            baselines[(method, seed)] = run

        missing = [seed for seed in SEEDS if (method, seed) not in baselines]
        if missing:
            raise FileNotFoundError(
                f"Missing clean controls for {method}, seeds {missing} under {dirs[method]}"
            )
    return baselines, dirs


def variant(run: dict) -> str:
    args = run["args"]
    if run["attack"] == "label_flip":
        return f"shift{args['label_flip_shift']}"
    if run["attack"] == "update":
        return f"scale{args['update_scale']}"
    if run["attack"] == "backdoor":
        return (
            f"ratio{args['backdoor_ratio']}_patch{args['backdoor_patch']}"
            f"_scale{args['backdoor_update_scale']}"
        )
    return "none"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/a_classic"))
    args = parser.parse_args()
    results_dir = args.results_dir

    runs = load_attack_runs(results_dir)
    baselines, baseline_dirs = load_clean_controls(results_dir)
    output_dir = results_dir

    baseline_rows = []
    for method in METHODS:
        for seed in range(5):
            run = baselines.get((method, seed))
            if run is None:
                continue
            baseline_rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "clean_acc": run["clean_acc_final"],
                    "used_in_paired_delta": seed in SEEDS,
                    "run_dir": str(run["_dir"].relative_to(results_dir.resolve().parent)),
                }
            )
    write_csv(output_dir / "clean_baselines_used.csv", baseline_rows)

    per_seed = []
    for run in sorted(runs, key=lambda r: (ATTACKS.index(r["attack"]), METHODS.index(r["aggregation"]), r["seed"])):
        method, seed = run["aggregation"], run["seed"]
        baseline = baselines[(method, seed)]["clean_acc_final"]
        per_seed.append(
            {
                "attack": run["attack"],
                "variant": variant(run),
                "method": method,
                "seed": seed,
                "clean_acc": run["clean_acc_final"],
                "asr": run["asr_final"],
                "clean_baseline_acc": baseline,
                "delta_acc_vs_clean": run["clean_acc_final"] - baseline,
                "malicious_weight_share": run["mean_malicious_weight_share"],
                "malicious_norm_ratio": run["mean_malicious_norm_ratio"],
                "malicious_cos_honest_mean": run["mean_malicious_cos_honest_mean"],
                "malicious_max_benign_cos": run["mean_malicious_max_benign_cos"],
                "pre_fallback_candidate_rate_malicious": run["mean_pre_fallback_candidate_rate_malicious"],
                "pre_fallback_candidate_rate_benign": run["mean_pre_fallback_candidate_rate_benign"],
                "flagged_rate_malicious": run["mean_flagged_rate_malicious"],
                "flagged_rate_benign": run["mean_flagged_rate_benign"],
                "fallback_rounds": run["fallback_rounds"],
            }
        )
    write_csv(output_dir / "per_seed_with_clean_delta.csv", per_seed)

    aggregate = []
    for attack in ATTACKS:
        for method in METHODS:
            selected = [row for row in per_seed if row["attack"] == attack and row["method"] == method]
            assert len(selected) == 3
            acc = [row["clean_acc"] for row in selected]
            delta = [row["delta_acc_vs_clean"] for row in selected]
            base = [row["clean_baseline_acc"] for row in selected]
            all_base = [r["clean_acc_final"] for (m, _), r in baselines.items() if m == method]
            asrs = [row["asr"] for row in selected if row["asr"] is not None]
            aggregate.append(
                {
                    "attack": attack,
                    "method": method,
                    "variant": selected[0]["variant"],
                    "n_attack": len(selected),
                    "acc_mean": mean(acc),
                    "acc_std": sample_std(acc),
                    "paired_clean_mean": mean(base),
                    "paired_clean_std": sample_std(base),
                    "delta_acc_mean": mean(delta),
                    "delta_acc_std": sample_std(delta),
                    "available_clean_n": len(all_base),
                    "available_clean_mean": mean(all_base),
                    "available_clean_std": sample_std(all_base),
                    "asr_mean": mean(asrs) if asrs else "",
                    "asr_std": sample_std(asrs) if asrs else "",
                    "fallback_rounds_mean": mean([row["fallback_rounds"] for row in selected]),
                    "pre_fallback_candidate_rate_malicious_mean": (
                        mean([row["pre_fallback_candidate_rate_malicious"] for row in selected])
                        if selected[0]["pre_fallback_candidate_rate_malicious"] is not None
                        else ""
                    ),
                    "malicious_weight_share_mean": (
                        mean([row["malicious_weight_share"] for row in selected])
                        if selected[0]["malicious_weight_share"] is not None
                        else ""
                    ),
                }
            )
    write_csv(output_dir / "aggregate_with_clean_delta.csv", aggregate)

    print("VALIDATED: 45 attack runs and required clean controls")
    print(f"clean-control sources: { {m: str(p.relative_to(results_dir.resolve().parent)) for m, p in baseline_dirs.items()} }")
    print("\nmethod        attack        ACC mean±std       paired clean       ΔACC mean±std      ASR mean±std")
    for row in aggregate:
        asr = (
            f"{row['asr_mean']:.4f}±{row['asr_std']:.4f}"
            if row["asr_mean"] != ""
            else "-"
        )
        print(
            f"{row['method']:13s} {row['attack']:13s} "
            f"{row['acc_mean']:.4f}±{row['acc_std']:.4f}     "
            f"{row['paired_clean_mean']:.4f}±{row['paired_clean_std']:.4f}     "
            f"{row['delta_acc_mean']:+.4f}±{row['delta_acc_std']:.4f}     {asr}"
        )
    print(f"\nwrote CSV tables under {output_dir}")


if __name__ == "__main__":
    main()
