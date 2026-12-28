"""Validate and pair the single-seed full CIFAR-10 anchor experiment.

The anchor is deliberately descriptive: one seed, 20 rounds, 50,000 training
and 10,000 test images, eight Dirichlet(0.5) clients, one local epoch.  This
script only reads experimental artefacts and writes CSV tables; it does not
create figures or report documents.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


SEED = 0
METHODS = ("fedavg", "median", "trimmed_mean", "multi_krum", "fedtrust")
ATTACKS = ("none", "label_flip", "update", "backdoor")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_protocol(
    run: dict, config: dict, *, attack: str, method: str, seed: int = SEED
) -> None:
    name = run["run_name"]
    expected_args = {
        "dataset": "cifar10",
        "partition": "dirichlet",
        "dirichlet_alpha": 0.5,
        "num_clients": 8,
        "sample_rate": 1.0,
        "attack": attack,
        "malicious_clients": 0 if attack == "none" else 2,
        "aggregation": method,
        "rounds": 20,
        "local_epochs": 1,
        "max_train_samples": 0,
        "max_test_samples": 0,
        "batch_size": 64,
        "lr": 0.01,
        "seed": seed,
        "ft_fallback": "all",
    }
    args = run["args"]
    for key, expected in expected_args.items():
        if args[key] != expected:
            raise ValueError(
                f"{name}: {key}={args[key]!r}, expected {expected!r}"
            )
    if run["aggregation"] != method or run["attack"] != attack or run["seed"] != seed:
        raise ValueError(f"{name}: unexpected run metadata")
    if config.get("num_train_samples") != 50000 or config.get("num_test_samples") != 10000:
        raise ValueError(
            f"{name}: actual samples were train={config.get('num_train_samples')}, "
            f"test={config.get('num_test_samples')}; expected the full 50,000/10,000"
        )
    if attack == "label_flip" and args["label_flip_shift"] != 1:
        raise ValueError(f"{name}: unexpected label-flip shift")
    if attack == "update" and (
        args["update_mode"] != "scale" or args["update_scale"] != 5.0
    ):
        raise ValueError(f"{name}: unexpected update attack configuration")
    if attack == "backdoor" and (
        args["backdoor_target"] != 0
        or args["backdoor_ratio"] != 0.3
        or args["backdoor_patch"] != 4
        or args["backdoor_update_scale"] != 1.0
    ):
        raise ValueError(f"{name}: unexpected backdoor configuration")


def load_runs(results_dir: Path) -> dict[tuple[str, str], dict]:
    runs: dict[tuple[str, str], dict] = {}
    for attack in ATTACKS:
        for method in METHODS:
            name = f"{attack}_{method}_s{SEED}"
            run_dir = results_dir / name
            summary_path = run_dir / "summary.json"
            config_path = run_dir / "config.json"
            metrics_path = run_dir / "metrics.csv"
            missing = [p for p in (summary_path, config_path, metrics_path) if not p.exists()]
            if missing:
                raise FileNotFoundError(f"{name}: missing {', '.join(p.name for p in missing)}")
            run = read_json(summary_path)
            config = read_json(config_path)
            if run["run_name"] != name:
                raise ValueError(f"{name}: summary run_name is {run['run_name']!r}")
            check_protocol(run, config, attack=attack, method=method)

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
                raise ValueError(f"{name}: ASR should be empty outside the backdoor run")

            run["_dir"] = run_dir
            runs[(attack, method)] = run
    if len(runs) != len(ATTACKS) * len(METHODS):
        raise ValueError(f"expected 20 unique runs, found {len(runs)}")
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/a_full_anchor"))
    args = parser.parse_args()
    results_dir = args.results_dir
    runs = load_runs(results_dir)

    per_run: list[dict] = []
    aggregate: list[dict] = []
    for attack in ATTACKS:
        for method in METHODS:
            run = runs[(attack, method)]
            clean = runs[("none", method)]["clean_acc_final"]
            delta = run["clean_acc_final"] - clean
            item = {
                "attack": attack,
                "method": method,
                "seed": SEED,
                "clean_acc": run["clean_acc_final"],
                "asr": run["asr_final"] if attack == "backdoor" else "",
                "clean_baseline_acc": clean,
                "delta_acc_vs_clean": delta,
                "delta_acc_vs_clean_pp": 100.0 * delta,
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
                "malicious_max_benign_cos": run["mean_malicious_max_benign_cos"],
                "duration_sec": run["duration_sec"],
                "run_dir": str(run["_dir"]),
            }
            per_run.append(item)
            aggregate.append(
                {
                    "attack": attack,
                    "method": method,
                    "seed": SEED,
                    "clean_baseline_acc": clean,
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
                }
            )

    write_csv(results_dir / "per_run.csv", per_run)
    write_csv(results_dir / "aggregate.csv", aggregate)
    print(
        "VALIDATED: 20 full-data runs (50,000 train / 10,000 test, 20 rounds, seed 0); "
        "clean controls are paired by aggregation method"
    )
    print("\nattack         method        ACC     ΔACC pp    ASR     fallback  preCandMal  flagMal  weightMal")
    for row in aggregate:
        asr = "-" if row["asr"] == "" else f"{100.0 * row['asr']:.2f}%"
        pcm = row["pre_fallback_candidate_rate_malicious"]
        fm = row["flagged_rate_malicious"]
        wm = row["malicious_weight_share"]
        print(
            f"{row['attack']:<14} {row['method']:<13} "
            f"{100.0 * row['clean_acc']:6.2f}  {row['delta_acc_vs_clean_pp']:+8.2f}  "
            f"{asr:<7} {row['fallback_rounds']:>3}/20   "
            f"{'-' if pcm is None else format(pcm, '.4f'):>6}   "
            f"{'-' if fm is None else format(fm, '.4f'):>6}   "
            f"{'-' if wm is None else format(wm, '.4f'):>6}"
        )
    print(f"\nwrote {results_dir / 'per_run.csv'} and {results_dir / 'aggregate.csv'}")


if __name__ == "__main__":
    main()
