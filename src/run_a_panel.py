"""Run the direction-A attack panel in parallel and keep one log per run.

This is a thin orchestrator around ``src.train``.  It does not create plots or a
report; it only executes the experiment grid and leaves the usual raw CSV/JSON
files next to a ``train.log`` in every run directory.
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
ATTACKS = ["none", "stealth", "mimic"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="并行运行方向 A：干净 / stealth / mimic 防御面板")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=ATTACKS)
    parser.add_argument("--results-dir", default="results/a_panel")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4, help="每个训练进程的 PyTorch CPU 线程数")
    parser.add_argument("--rounds", type=int, default=8, help="全局训练轮数")
    parser.add_argument("--local-epochs", type=int, default=1, help="每轮本地训练 epoch 数")
    parser.add_argument("--max-train-samples", type=int, default=12000, help="全部客户端合计最多使用的训练样本；0 为全部")
    parser.add_argument("--max-test-samples", type=int, default=2000, help="测试集最多使用的样本；0 为全部")
    parser.add_argument("--overwrite", action="store_true", help="重跑已有 summary.json 的实验")
    args = parser.parse_args()
    if args.rounds < 1 or args.local_epochs < 1:
        parser.error("--rounds 和 --local-epochs 必须 >= 1")
    if args.max_train_samples < 0 or args.max_test_samples < 0:
        parser.error("--max-train-samples 和 --max-test-samples 必须 >= 0")
    return args


def build_command(
    seed: int,
    attack: str,
    method: str,
    threads: int,
    results_dir: str,
    run_name: str,
    *,
    rounds: int = 8,
    local_epochs: int = 1,
    max_train_samples: int = 12000,
    max_test_samples: int = 2000,
) -> list[str]:
    command = [
        sys.executable, "-m", "src.train",
        "--dataset", "cifar10",
        "--partition", "dirichlet", "--dirichlet-alpha", "0.5",
        "--num-clients", "8",
        "--malicious-clients", "0" if attack == "none" else "2",
        "--sample-rate", "1.0",
        "--max-train-samples", str(max_train_samples), "--max-test-samples", str(max_test_samples),
        "--attack", attack, "--aggregation", method,
        "--rounds", str(rounds), "--local-epochs", str(local_epochs), "--batch-size", "64",
        "--lr", "0.01", "--device", "cpu", "--seed", str(seed),
        "--torch-threads", str(threads),
        "--results-dir", results_dir, "--run-name", run_name,
    ]
    if attack == "stealth":
        command += ["--stealth-z", "1.0", "--stealth-budget-quantile", "0.5"]
    command += ["--overwrite"]
    return command


def main() -> int:
    args = parse_args()
    if args.workers < 1 or args.threads < 1:
        raise SystemExit("--workers 和 --threads 必须为正整数")
    results_root = Path(args.results_dir)
    if not results_root.is_absolute():
        results_root = ROOT / results_root
    results_root.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[int, str, str, str, Path]] = []
    for seed in args.seeds:
        for attack in args.attacks:
            for method in args.methods:
                run_name = f"s{seed}_{attack}_{method}"
                run_dir = results_root / run_name
                if (run_dir / "summary.json").exists() and not args.overwrite:
                    print(f"[skip] {run_name} 已有 summary.json", flush=True)
                    continue
                jobs.append((seed, attack, method, run_name, run_dir))

    def run_one(job: tuple[int, str, str, str, Path]) -> tuple[str, int]:
        seed, attack, method, run_name, run_dir = job
        run_dir.mkdir(parents=True, exist_ok=True)
        command = build_command(
            seed,
            attack,
            method,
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
        futures = {pool.submit(run_one, job): job[3] for job in jobs}
        for future in as_completed(futures):
            name = futures[future]
            try:
                future.result()
            except Exception as exc:  # 继续收完其他任务的日志，最后统一失败退出
                failures.append(f"{name}: {exc}")
                print(f"[fail] {failures[-1]}", flush=True)

    print(f"[summary] finished={len(jobs) - len(failures)} total={len(jobs)} failed={len(failures)}", flush=True)
    for failure in failures:
        print(f"[failure] {failure}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
