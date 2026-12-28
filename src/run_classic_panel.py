"""Run the canonical poisoning attacks against all aggregators in parallel.

This runner is a thin orchestrator around ``src.train``. It only writes the
usual raw run directories, per-run training logs, and an orchestrator log; it
does not generate plots or report documents.

Protocol defaults deliberately match the later direction-A experiments:
CIFAR-10 Dirichlet(0.5), 8 clients (2 malicious), 20 rounds, one local epoch,
12k train / 2k test samples. FedTrust uses the opt-in all-client fallback so
this matrix is directly comparable to the fallback ablation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
METHODS = ["fedavg", "median", "trimmed_mean", "multi_krum", "fedtrust"]
ATTACKS = ["label_flip", "update", "backdoor"]
ATTACK_CHOICES = ["none", *ATTACKS]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="并行运行经典投毒攻击 × 聚合器（真实 CIFAR-10，仅实验产物）"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--attacks", nargs="+", choices=ATTACK_CHOICES, default=ATTACKS)
    parser.add_argument("--results-dir", default="results/a_classic")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--max-train-samples", type=int, default=12000)
    parser.add_argument("--max-test-samples", type=int, default=2000)
    parser.add_argument("--label-flip-shift", type=int, default=1)
    parser.add_argument("--update-mode", choices=["scale", "sign_flip", "noise"], default="scale")
    parser.add_argument("--update-scale", type=float, default=5.0)
    parser.add_argument("--backdoor-target", type=int, default=0)
    parser.add_argument("--backdoor-ratio", type=float, default=0.3)
    parser.add_argument("--backdoor-patch", type=int, default=4)
    parser.add_argument("--backdoor-update-scale", type=float, default=1.0)
    parser.add_argument("--ft-fallback", choices=["top_half", "all"], default="all")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workers < 1 or args.threads < 1:
        parser.error("--workers 和 --threads 必须为正整数")
    if args.rounds < 1 or args.local_epochs < 1:
        parser.error("--rounds 和 --local-epochs 必须 >= 1")
    if args.max_train_samples < 0 or args.max_test_samples < 0:
        parser.error("--max-train-samples 和 --max-test-samples 必须 >= 0")
    if not 0.0 <= args.backdoor_ratio <= 1.0:
        parser.error("--backdoor-ratio 必须在 [0,1] 内")
    if args.backdoor_patch < 1:
        parser.error("--backdoor-patch 必须 >= 1")
    return args


def run_name(attack: str, method: str, seed: int) -> str:
    return f"{attack}_{method}_s{seed}"


def build_command(args: argparse.Namespace, seed: int, attack: str, method: str) -> list[str]:
    command = [
        sys.executable, "-m", "src.train",
        "--dataset", "cifar10",
        "--partition", "dirichlet", "--dirichlet-alpha", "0.5",
        "--num-clients", "8",
        "--sample-rate", "1.0",
        "--max-train-samples", str(args.max_train_samples),
        "--max-test-samples", str(args.max_test_samples),
        "--attack", attack, "--malicious-clients", "2",
        "--aggregation", method,
        "--rounds", str(args.rounds), "--local-epochs", str(args.local_epochs),
        "--batch-size", "64", "--lr", "0.01",
        "--device", "cpu", "--seed", str(seed),
        "--torch-threads", str(args.threads),
        "--results-dir", str(args.results_dir),
        "--run-name", run_name(attack, method, seed),
        "--ft-fallback", args.ft_fallback,
        "--overwrite",
    ]
    if attack == "label_flip":
        command += ["--label-flip-shift", str(args.label_flip_shift)]
    elif attack == "update":
        command += [
            "--update-mode", args.update_mode,
            "--update-scale", str(args.update_scale),
        ]
    elif attack == "backdoor":
        command += [
            "--backdoor-target", str(args.backdoor_target),
            "--backdoor-ratio", str(args.backdoor_ratio),
            "--backdoor-patch", str(args.backdoor_patch),
            "--backdoor-update-scale", str(args.backdoor_update_scale),
        ]
    return command


def main(argv=None) -> int:
    args = parse_args(argv)
    results_root = Path(args.results_dir)
    if not results_root.is_absolute():
        results_root = ROOT / results_root
    results_root.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[int, str, str, Path]] = []
    for seed in args.seeds:
        for attack in args.attacks:
            for method in args.methods:
                name = run_name(attack, method, seed)
                run_dir = results_root / name
                if (run_dir / "summary.json").exists() and not args.overwrite:
                    print(f"[skip] {name} 已有 summary.json", flush=True)
                    continue
                jobs.append((seed, attack, method, run_dir))

    def run_one(job: tuple[int, str, str, Path]) -> tuple[str, int]:
        seed, attack, method, run_dir = job
        name = run_dir.name
        run_dir.mkdir(parents=True, exist_ok=True)
        command = build_command(args, seed, attack, method)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        env["OMP_NUM_THREADS"] = str(args.threads)
        env["MKL_NUM_THREADS"] = str(args.threads)
        print(f"[start] {name}", flush=True)
        with (run_dir / "train.log").open("w", encoding="utf-8") as log:
            log.write("$ " + subprocess.list2cmdline(command) + "\n\n")
            log.flush()
            completed = subprocess.run(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        print(f"[done] {name} code={completed.returncode}", flush=True)
        if completed.returncode != 0:
            raise RuntimeError(f"{name} 退出码 {completed.returncode}；见 {run_dir / 'train.log'}")
        return name, completed.returncode

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, job): job[3].name for job in jobs}
        for future in as_completed(futures):
            name = futures[future]
            try:
                future.result()
            except Exception as exc:
                failures.append(f"{name}: {exc}")
                print(f"[fail] {failures[-1]}", flush=True)

    print(f"[summary] finished={len(jobs) - len(failures)} total={len(jobs)} failed={len(failures)}", flush=True)
    for failure in failures:
        print(f"[failure] {failure}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
