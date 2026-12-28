"""Analyze the focused backdoor follow-up without modifying earlier matrices.

Inputs
------
* ``results/a_classic``: original 45-run matrix (three seeds; FedTrust=all).
* ``results/a_backdoor_ft_tophalf``: FedTrust default fallback, seeds 0..4.
* ``results/a_backdoor_ext``: Median/Multi-Krum backdoor, seeds 3,4.
* ``results/a_backdoor_ext_other``: FedAvg/Trimmed Mean backdoor, seeds 3,4.
* clean controls: a_long_otherbaselines, a_long_krum, a_long_fedtrust,
  a_ft_gate_fallback, plus the new seed-3/4 controls in a_clean_ext
  (Median) and a_clean_ext_other (FedAvg/Trimmed Mean).

Only CSV tables and a terminal summary are produced; no figures or report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


COMMON_ARGS = {
    "dataset": "cifar10",
    "partition": "dirichlet",
    "dirichlet_alpha": 0.5,
    "num_clients": 8,
    "rounds": 20,
    "local_epochs": 1,
    "max_train_samples": 12000,
    "max_test_samples": 2000,
    "batch_size": 64,
    "lr": 0.01,
}
BACKDOOR_ARGS = {
    "backdoor_target": 0,
    "backdoor_ratio": 0.3,
    "backdoor_patch": 4,
    "backdoor_update_scale": 1.0,
}
SETTINGS = (
    ("fedavg", "", [0, 1, 2, 3, 4]),
    ("median", "", [0, 1, 2, 3, 4]),
    ("trimmed_mean", "", [0, 1, 2, 3, 4]),
    ("multi_krum", "", [0, 1, 2, 3, 4]),
    ("fedtrust_top_half", "top_half", [0, 1, 2, 3, 4]),
    ("fedtrust_all_fallback", "all", [0, 1, 2]),
)


def read_summary(run_dir: Path) -> dict:
    path = run_dir / "summary.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values: list[float]) -> float:
    return statistics.fmean(values)


def sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else float("nan")


def fallback_name(summary: dict) -> str | None:
    if summary["aggregation"] != "fedtrust":
        return None
    return summary["args"].get("ft_fallback") or "top_half"


def validate_run(summary: dict, *, method: str, seed: int, attack: str,
                 fallback: str = "") -> None:
    args = summary["args"]
    label = summary["run_name"]
    if summary["aggregation"] != method or summary["seed"] != seed or summary["attack"] != attack:
        raise ValueError(f"{label}: identity mismatch")
    for key, expected in COMMON_ARGS.items():
        if args[key] != expected:
            raise ValueError(f"{label}: {key}={args[key]!r}, expected {expected!r}")
    expected_malicious = 2 if attack == "backdoor" else 0
    if args["malicious_clients"] != expected_malicious:
        raise ValueError(f"{label}: malicious_clients={args['malicious_clients']!r}")
    if attack == "backdoor":
        for key, expected in BACKDOOR_ARGS.items():
            if args[key] != expected:
                raise ValueError(f"{label}: {key}={args[key]!r}, expected {expected!r}")
    if method == "fedtrust":
        expected_fallback = fallback or "top_half"
        if fallback_name(summary) != expected_fallback:
            raise ValueError(f"{label}: fallback={fallback_name(summary)!r}, expected {expected_fallback!r}")
        for key, expected in {
            "ft_clip": True, "ft_votes": True, "kd": 2.5, "vote_cos_threshold": 0.5,
            "temperature": 0.2, "reputation_lambda": 0.7, "geo_iters": 30,
        }.items():
            if args[key] != expected:
                raise ValueError(f"{label}: {key}={args[key]!r}, expected {expected!r}")
    if attack == "backdoor":
        if summary["asr_final"] is None or not math.isfinite(summary["asr_final"]):
            raise ValueError(f"{label}: missing ASR")
    elif summary["asr_final"] is not None:
        raise ValueError(f"{label}: ASR should be null")
    if not math.isfinite(summary["clean_acc_final"]):
        raise ValueError(f"{label}: non-finite ACC")


def clean_path(root: Path, method: str, seed: int, fallback: str = "") -> Path:
    if method in ("fedavg", "trimmed_mean"):
        if seed in (3, 4):
            return root / "a_clean_ext_other" / f"s{seed}_none_{method}"
        if seed not in (0, 1, 2):
            raise ValueError(f"no clean {method} control for seed {seed}")
        return root / "a_long_otherbaselines" / f"s{seed}_none_{method}"
    if method == "median":
        if seed in (0, 1, 2):
            return root / "a_long_otherbaselines" / f"s{seed}_none_median"
        return root / "a_clean_ext" / f"s{seed}_none_median"
    if method == "multi_krum":
        return root / "a_long_krum" / f"s{seed}_none_multi_krum"
    if method == "fedtrust":
        if fallback == "all":
            return root / "a_ft_gate_fallback" / f"votes0p5_kd2p5_fball_clean_s{seed}"
        return root / "a_long_fedtrust" / f"s{seed}_none_fedtrust"
    raise ValueError(method)


def attack_path(root: Path, method: str, seed: int, fallback: str) -> Path:
    if method == "fedtrust" and fallback == "top_half":
        return root / "a_backdoor_ft_tophalf" / f"backdoor_fedtrust_s{seed}"
    if method == "fedtrust" and fallback == "all":
        return root / "a_classic" / f"backdoor_fedtrust_s{seed}"
    if method in ("median", "multi_krum") and seed in (3, 4):
        return root / "a_backdoor_ext" / f"backdoor_{method}_s{seed}"
    if method in ("fedavg", "trimmed_mean") and seed in (3, 4):
        return root / "a_backdoor_ext_other" / f"backdoor_{method}_s{seed}"
    return root / "a_classic" / f"backdoor_{method}_s{seed}"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/a_backdoor_followup"))
    args = parser.parse_args()

    rows: list[dict] = []
    for setting, fallback, seeds in SETTINGS:
        method = "fedtrust" if setting.startswith("fedtrust") else setting
        for seed in seeds:
            cp = clean_path(args.results_root, method, seed, fallback)
            ap = attack_path(args.results_root, method, seed, fallback)
            clean = read_summary(cp)
            attack = read_summary(ap)
            validate_run(clean, method=method, seed=seed, attack="none", fallback=fallback)
            validate_run(attack, method=method, seed=seed, attack="backdoor", fallback=fallback)
            rows.append({
                "setting": setting,
                "method": method,
                "ft_fallback": fallback,
                "seed": seed,
                "clean_acc": clean["clean_acc_final"],
                "attack_acc": attack["clean_acc_final"],
                "delta_acc": attack["clean_acc_final"] - clean["clean_acc_final"],
                "asr": attack["asr_final"],
                "flagged_rate_malicious": attack["mean_flagged_rate_malicious"],
                "flagged_rate_benign": attack["mean_flagged_rate_benign"],
                "pre_fallback_candidate_rate_malicious": attack["mean_pre_fallback_candidate_rate_malicious"],
                "pre_fallback_candidate_rate_benign": attack["mean_pre_fallback_candidate_rate_benign"],
                "fallback_rounds": attack["fallback_rounds"],
                "malicious_weight_share": attack["mean_malicious_weight_share"],
                "malicious_norm_ratio": attack["mean_malicious_norm_ratio"],
                "malicious_cos_honest_mean": attack["mean_malicious_cos_honest_mean"],
                "malicious_max_benign_cos": attack["mean_malicious_max_benign_cos"],
                "clean_source": str(cp),
                "attack_source": str(ap),
            })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "per_seed.csv", rows)

    aggregate: list[dict] = []
    for setting, fallback, seeds in SETTINGS:
        group = [row for row in rows if row["setting"] == setting]
        assert [row["seed"] for row in group] == seeds
        attack_acc = [row["attack_acc"] for row in group]
        clean_acc = [row["clean_acc"] for row in group]
        delta = [row["delta_acc"] for row in group]
        asr = [row["asr"] for row in group]
        aggregate.append({
            "setting": setting,
            "method": group[0]["method"],
            "ft_fallback": fallback,
            "n": len(group),
            "clean_acc_mean": mean(clean_acc),
            "clean_acc_std": sample_std(clean_acc),
            "attack_acc_mean": mean(attack_acc),
            "attack_acc_std": sample_std(attack_acc),
            "delta_acc_mean": mean(delta),
            "delta_acc_std": sample_std(delta),
            "asr_mean": mean(asr),
            "asr_std": sample_std(asr),
            "asr_min": min(asr),
            "asr_max": max(asr),
            "asr_median": statistics.median(asr),
            "fallback_rounds_mean": mean([row["fallback_rounds"] for row in group]),
            "pre_candidate_malicious_mean": (
                mean([row["pre_fallback_candidate_rate_malicious"] for row in group])
                if group[0]["pre_fallback_candidate_rate_malicious"] is not None else ""
            ),
            "pre_candidate_benign_mean": (
                mean([row["pre_fallback_candidate_rate_benign"] for row in group])
                if group[0]["pre_fallback_candidate_rate_benign"] is not None else ""
            ),
            "malicious_weight_share_mean": (
                mean([row["malicious_weight_share"] for row in group])
                if group[0]["malicious_weight_share"] is not None else ""
            ),
        })
    write_csv(args.out_dir / "aggregate.csv", aggregate)

    print("VALIDATED: all new and reused records match the common 20-round protocol")
    print(f"{'setting':23s} {'n':>2s} {'cleanACC':>9s} {'atkACC':>9s} {'delta pp':>9s} "
          f"{'ASR mean±sd':>17s} {'min..max':>17s}")
    for row in aggregate:
        print(f"{row['setting']:23s} {row['n']:2d} {100*row['clean_acc_mean']:9.2f} "
              f"{100*row['attack_acc_mean']:9.2f} {100*row['delta_acc_mean']:+9.2f} "
              f"{100*row['asr_mean']:8.2f}±{100*row['asr_std']:<6.2f} "
              f"{100*row['asr_min']:7.2f}..{100*row['asr_max']:<7.2f}")
    print("\nASR by seed:")
    for setting, _, seeds in SETTINGS:
        vals = [row["asr"] for row in rows if row["setting"] == setting]
        print(f"{setting:23s} " + "  ".join(f"s{seed}={100*val:.2f}%" for seed, val in zip(seeds, vals)))
    print("\nFedTrust diagnostics:")
    for row in rows:
        if row["method"] == "fedtrust":
            print(
                f"{row['setting']:23s} s{row['seed']} fallback={row['fallback_rounds']:2d}/20 "
                f"preCandMal={row['pre_fallback_candidate_rate_malicious']:.3f} "
                f"preCandBen={row['pre_fallback_candidate_rate_benign']:.3f} "
                f"flagMal={row['flagged_rate_malicious']:.3f} weightMal={row['malicious_weight_share']:.3f}"
            )
    print(f"\nwrote {args.out_dir / 'per_seed.csv'} and {args.out_dir / 'aggregate.csv'}")


if __name__ == "__main__":
    main()
