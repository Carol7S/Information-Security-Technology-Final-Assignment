"""Validate and aggregate the full-data CIFAR-10 attack matrix.

The original seed-0 anchor contains all four attacks.  The backdoor follow-up
contains seeds 1–2 for clean/backdoor, while the other-attacks follow-up
contains seeds 1–2 for label flipping and update scaling.  Clean controls for
seeds 1–2 are reused from the backdoor follow-up because those runs used the
same protocol.  The optional ``--seeds 0 1 2 3 4`` mode adds seeds 3–4 from the
all-scenario extension directory while leaving the original seeds-0–2 audit
unchanged.  This script only audits raw artefacts and writes CSV tables; it
creates no figures or report documents.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from .analyze_full_anchor import METHODS, check_protocol, read_json, write_csv
from .analyze_full_backdoor import aggregate_rows, paired_rows


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
ATTACKS = ("none", "label_flip", "update", "backdoor")


def source_for_seed(
    seed: int,
    attack: str,
    *,
    anchor_dir: Path,
    backdoor_dir: Path,
    other_dir: Path,
    extension_dir: Path | None = None,
) -> Path:
    """Return the directory that holds a validated run for this seed/attack."""
    if attack not in ATTACKS:
        raise ValueError(f"unsupported attack {attack!r}")
    if seed == 0:
        return anchor_dir
    if seed in (1, 2):
        if attack in ("none", "backdoor"):
            return backdoor_dir
        return other_dir
    if seed in (3, 4) and extension_dir is not None:
        return extension_dir
    raise ValueError(
        f"unsupported seed {seed!r} for this source layout"
        + ("; seeds 3–4 require extension_dir" if seed in (3, 4) else "")
    )


def load_runs(
    anchor_dir: Path,
    backdoor_dir: Path,
    other_dir: Path,
    extension_dir: Path | None = None,
    *,
    seeds: tuple[int, ...] = SEEDS,
) -> list[dict]:
    """Load and strictly validate the expected full-data runs."""
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must be unique, got {seeds!r}")
    runs: list[dict] = []
    for seed in seeds:
        for attack in ATTACKS:
            source = source_for_seed(
                seed,
                attack,
                anchor_dir=anchor_dir,
                backdoor_dir=backdoor_dir,
                other_dir=other_dir,
                extension_dir=extension_dir,
            )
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
                    raise ValueError(
                        f"{name}: summary run_name is {run['run_name']!r} under {source}"
                    )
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
                    raise ValueError(f"{name}: ASR should be empty outside a backdoor run")

                run["_dir"] = run_dir
                runs.append(run)
    expected = len(seeds) * len(ATTACKS) * len(METHODS)
    if len(runs) != expected:
        raise ValueError(f"expected {expected} unique runs, found {len(runs)}")
    return runs


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--anchor-dir", type=Path, default=ROOT / "results" / "a_full_anchor"
    )
    parser.add_argument(
        "--backdoor-dir", type=Path, default=ROOT / "results" / "a_full_backdoor"
    )
    parser.add_argument(
        "--other-dir", type=Path, default=ROOT / "results" / "a_full_other_attacks"
    )
    parser.add_argument(
        "--extension-dir",
        type=Path,
        default=ROOT / "results" / "a_full_seeds34",
        help="all-scenario full-data runs for seeds 3–4",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(SEEDS),
        help="seeds to audit, in order; default 0 1 2 (use 0 1 2 3 4 for the extended matrix)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "a_full_matrix"
    )
    args = parser.parse_args(argv)

    seeds = tuple(args.seeds)
    runs = load_runs(
        args.anchor_dir,
        args.backdoor_dir,
        args.other_dir,
        args.extension_dir,
        seeds=seeds,
    )
    per_seed = paired_rows(runs, attacks=ATTACKS, seeds=seeds)
    aggregate = aggregate_rows(per_seed, attacks=ATTACKS, seeds=seeds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    n = len(seeds)
    per_seed_path = args.output_dir / f"per_seed_n{n}.csv"
    aggregate_path = args.output_dir / f"aggregate_n{n}.csv"
    write_csv(per_seed_path, per_seed)
    write_csv(aggregate_path, aggregate)

    print(
        f"VALIDATED: {len(runs)} full-data runs = {len(METHODS)} aggregators x seeds "
        f"{','.join(str(seed) for seed in seeds)} x "
        "{clean, label_flip, update, backdoor}; 50,000 train / 10,000 test images; 20 rounds"
    )
    print(
        "\nattack      method        n  ACC mean±sd       baseline mean±sd  "
        "ΔACC pp mean±sd    ASR mean±sd"
    )
    for row in aggregate:
        asr = (
            f"{100 * row['asr_mean']:5.2f}±{100 * row['asr_std']:5.2f}"
            if row["attack"] == "backdoor"
            else "—"
        )
        print(
            f"{row['attack']:<11} {row['method']:<13} {row['n_seeds']:>2}  "
            f"{100 * row['clean_acc_mean']:6.2f}±{100 * row['clean_acc_std']:5.2f}   "
            f"{100 * row['paired_baseline_acc_mean']:6.2f}±{100 * row['paired_baseline_acc_std']:5.2f}       "
            f"{row['delta_acc_mean_pp']:+7.2f}±{row['delta_acc_std_pp']:5.2f}   {asr}"
        )
    print(
        f"\nwrote {per_seed_path} and {aggregate_path}"
    )


if __name__ == "__main__":
    main()
