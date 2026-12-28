"""Run a direction-A stealth-strength calibration grid with one log per run.

The grid varies the shadow-direction coefficient ``z``, the norm-budget
quantile ``q``, the aggregator and the random seed.  It is a thin parallel
orchestrator around ``src.train`` and only writes raw experiment files.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
METHODS = ["fedavg", "median", "trimmed_mean", "multi_krum", "fedtrust"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="方向 A：stealth 的 z/q 强度校准（CIFAR-10 pilot）")
    parser.add_argument("--z-values", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0, 4.0, 8.0])
    parser.add_argument("--q-values", nargs="+", type=float, default=[0.5])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["fedtrust"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--results-dir", default="results/a_stealth_z")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4, help="每个训练进程的 PyTorch CPU 线程数")
    parser.add_argument("--rounds", type=int, default=8, help="全局训练轮数")
    parser.add_argument("--local-epochs", type=int, default=1, help="每轮本地训练 epoch 数")
    parser.add_argument("--max-train-samples", type=int, default=12000, help="全部客户端合计最多使用的训练样本；0 为全部")
    parser.add_argument("--max-test-samples", type=int, default=2000, help="测试集最多使用的样本；0 为全部")
    parser.add_argument("--overwrite", action="store_true", help="重跑已有 summary.json 的实验")
    args = parser.parse_args()
    if any(not math.isfinite(z) or z < 0.0 for z in args.z_values):
        parser.error("--z-values 必须全部是有限且 >= 0 的数")
    if any(not math.isfinite(q) or not 0.0 < q <= 1.0 for q in args.q_values):
        parser.error("--q-values 必须在 (0,1] 内")
    if args.rounds < 1 or args.local_epochs < 1:
        parser.error("--rounds 和 --local-epochs 必须 >= 1")
    if args.max_train_samples < 0 or args.max_test_samples < 0:
        parser.error("--max-train-samples 和 --max-test-samples 必须 >= 0")
    return args


def value_tag(value: float) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "m")


def build_command(
    seed: int,
    method: str,
    z: float,
    budget_quantile: float,
    threads: int,
    results_dir: str,
    run_name: str,
    *,
    rounds: int = 8,
    local_epochs: int = 1,
    max_train_samples: int = 12000,
    max_test_samples: int = 2000,
) -> list[str]:
    return [
        sys.executable, "-m", "src.train",
        "--dataset", "cifar10",
        "--partition", "dirichlet", "--dirichlet-alpha", "0.5",
        "--num-clients", "8", "--malicious-clients", "2", "--sample-rate", "1.0",
        "--max-train-samples", str(max_train_samples), "--max-test-samples", str(max_test_samples),
        "--attack", "stealth", "--stealth-z", str(z),
        "--stealth-budget-quantile", str(budget_quantile),
        "--aggregation", method,
        "--rounds", str(rounds), "--local-epochs", str(local_epochs), "--batch-size", "64",
        "--lr", "0.01", "--device", "cpu", "--seed", str(seed),
        "--torch-threads", str(threads),
        "--results-dir", results_dir, "--run-name", run_name,
        "--overwrite",
    ]


def main() -> int:
    args = parse_args()
    if args.workers < 1 or args.threads < 1:
        raise SystemExit("--workers 和 --threads 必须为正整数")
    results_root = Path(args.results_dir)
    if not results_root.is_absolute():
        results_root = ROOT / results_root
    results_root.mkdir(parents=True, exist_ok=True)

    jobs = []
    for seed in args.seeds:
        for method in args.methods:
            for z in args.z_values:
                for q in args.q_values:
                    run_name = f"stealth_{method}_z{value_tag(z)}_q{value_tag(q)}_s{seed}"
                    run_dir = results_root / run_name
                    if (run_dir / "summary.json").exists() and not args.overwrite:
                        print(f"[skip] {run_name} 已有 summary.json", flush=True)
                        continue
                    jobs.append((run_name, run_dir, seed, method, z, q))

    def run_one(job) -> tuple[str, int]:
        run_name, run_dir, seed, method, z, q = job
        run_dir.mkdir(parents=True, exist_ok=True)
        command = build_command(
            seed,
            method,
            z,
            q,
            args.threads,
            str(results_root),
            run_name,
            rounds=args.rounds,
            local_epochs=args.local_epochs,
            max_train_samples=args.max_train_samples,
            max_test_samples=args.max_test_samples,
        )
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        print(f"[start] {run_name}", flush=True)
        with (run_dir / "train.log").open("w", encoding="utf-8") as log:
            log.write("$ " + subprocess.list2cmdline(command) + "\n\n")
            log.flush()
            completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        print(f"[done] {run_name} code={completed.returncode}", flush=True)
        if completed.returncode != 0:
            raise RuntimeError(f"{run_name} 退出码 {completed.returncode}；见 {run_dir / 'train.log'}")
        return run_name, completed.returncode

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, job): job[0] for job in jobs}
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
