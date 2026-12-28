"""顺序运行实验矩阵；支持透传 CIFAR-10 子采样、非 IID 划分与隐蔽攻击参数。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHODS = ["fedavg", "median", "trimmed_mean", "multi_krum", "fedtrust"]
ATTACKS = ["none", "label_flip", "update", "backdoor", "stealth", "mimic"]


def parse_args():
    parser = argparse.ArgumentParser(description="运行 FedTrust-Agg 主实验矩阵")
    parser.add_argument("--dataset", choices=["cifar10", "synthetic"], default="cifar10")
    parser.add_argument("--data-dir", default="data/cifar10")
    parser.add_argument("--results-dir", default="results/runs")
    parser.add_argument("--prefix", default="main")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=ATTACKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-clients", type=int, default=6)
    parser.add_argument("--malicious-clients", type=int, default=1)
    parser.add_argument("--sample-rate", type=float, default=1.0)
    parser.add_argument("--partition", choices=["dirichlet", "iid"], default="dirichlet")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.5)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--update-mode", choices=["scale", "sign_flip", "noise"], default="scale")
    parser.add_argument("--update-scale", type=float, default=5.0)
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--stealth-z", type=float, default=1.0)
    parser.add_argument("--stealth-budget-quantile", type=float, default=0.5)
    parser.add_argument("--backdoor-target", type=int, default=0)
    parser.add_argument("--backdoor-ratio", type=float, default=0.3)
    parser.add_argument("--backdoor-patch", type=int, default=4)
    parser.add_argument("--backdoor-update-scale", type=float, default=1.0)
    parser.add_argument("--preclip", action="store_true", help="非 FedTrust 基线先做中位数范数裁剪")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--torch-threads", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    return parser.parse_args()


def build_command(args, seed: int, attack: str, method: str) -> tuple[list[str], str]:
    run_name = f"{args.prefix}_{attack}_{method}_seed{seed}"
    command = [
        sys.executable,
        "-m",
        "src.train",
        "--dataset",
        args.dataset,
        "--data-dir",
        str(args.data_dir),
        "--results-dir",
        str(args.results_dir),
        "--run-name",
        run_name,
        "--seed",
        str(seed),
        "--attack",
        attack,
        "--malicious-clients",
        str(args.malicious_clients if attack != "none" else 0),
        "--aggregation",
        method,
        "--rounds",
        str(args.rounds),
        "--local-epochs",
        str(args.local_epochs),
        "--batch-size",
        str(args.batch_size),
        "--num-clients",
        str(args.num_clients),
        "--sample-rate",
        str(args.sample_rate),
        "--partition",
        args.partition,
        "--dirichlet-alpha",
        str(args.dirichlet_alpha),
        "--max-train-samples",
        str(args.max_train_samples),
        "--max-test-samples",
        str(args.max_test_samples),
        "--update-mode",
        args.update_mode,
        "--update-scale",
        str(args.update_scale),
        "--noise-scale",
        str(args.noise_scale),
        "--stealth-z",
        str(args.stealth_z),
        "--stealth-budget-quantile",
        str(args.stealth_budget_quantile),
        "--backdoor-target",
        str(args.backdoor_target),
        "--backdoor-ratio",
        str(args.backdoor_ratio),
        "--backdoor-patch",
        str(args.backdoor_patch),
        "--backdoor-update-scale",
        str(args.backdoor_update_scale),
        "--device",
        args.device,
        "--torch-threads",
        str(args.torch_threads),
    ]
    if args.preclip:
        command.append("--preclip")
    if args.overwrite:
        command.append("--overwrite")
    return command, run_name


def main() -> int:
    args = parse_args()
    jobs = [
        (seed, attack, method)
        for seed in args.seeds
        for attack in args.attacks
        for method in args.methods
    ]
    for index, (seed, attack, method) in enumerate(jobs, start=1):
        command, _ = build_command(args, seed, attack, method)
        print(f"[{index}/{len(jobs)}] " + " ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
