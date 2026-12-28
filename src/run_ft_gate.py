"""Run a focused FedTrust-Agg gate diagnostic and keep the raw run files.

Each condition controls only the FedTrust vote/distance gates.  The training
model, data partition, attacks and optimiser stay identical to the direction-A
orchestrators.  No plots or report files are produced.

Example condition labels:
    votes0p25_kd2p5   votes on, cosine threshold 0.25, kd 2.5
    novotes_kd1p0     voting disabled, distance gate still active, kd 1.0
    votes0p5_kd2p5_fball  the empty-candidate fallback admits all clients
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
_NUMBER = r"\d+(?:p\d+)?"
_CONDITION_RE = re.compile(
    rf"^(?P<base>(?:votes{_NUMBER}_kd{_NUMBER}|novotes_kd{_NUMBER}))(?:_fb(?P<fallback>all))?$"
)
_VOTES_RE = re.compile(rf"^votes(?P<vote>{_NUMBER})_kd(?P<kd>{_NUMBER})$")
_NOVOTES_RE = re.compile(rf"^novotes_kd(?P<kd>{_NUMBER})$")
_SCENARIO_RE = re.compile(rf"^z(?P<z>{_NUMBER})$")


@dataclass(frozen=True)
class GateCondition:
    label: str
    use_votes: bool
    vote_cos_threshold: float | None
    kd: float
    fallback_policy: str = "top_half"


def _parse_number(text: str) -> float:
    return float(text.replace("p", "."))


def parse_condition(label: str) -> GateCondition:
    """Parse a stable condition label such as ``votes0p25_kd2p5``."""
    text = label.strip().lower()
    outer = _CONDITION_RE.fullmatch(text)
    if not outer:
        raise ValueError(
            "条件标签必须形如 votes0p25_kd2p5、novotes_kd1p0，"
            "或以 _fball 表示空候选时全部回退"
        )
    base = outer.group("base")
    fallback_policy = "all" if outer.group("fallback") == "all" else "top_half"
    matched = _VOTES_RE.fullmatch(base)
    if matched:
        vote = _parse_number(matched.group("vote"))
        kd = _parse_number(matched.group("kd"))
        if not -1.0 <= vote <= 1.0:
            raise ValueError("投票余弦阈值必须在 [-1, 1] 内")
        if not 0.0 <= kd < float("inf"):
            raise ValueError("kd 必须为有限且 >= 0 的数")
        return GateCondition(text, True, vote, kd, fallback_policy)
    matched = _NOVOTES_RE.fullmatch(base)
    if matched:
        kd = _parse_number(matched.group("kd"))
        if not 0.0 <= kd < float("inf"):
            raise ValueError("kd 必须为有限且 >= 0 的数")
        return GateCondition(text, False, None, kd, fallback_policy)
    raise ValueError(
        "条件标签必须形如 votes0p25_kd2p5 或 novotes_kd1p0"
    )


def parse_scenario(label: str) -> tuple[str, float | None]:
    """Return (attack, stealth z); clean uses attack=none and z=None."""
    text = label.strip().lower()
    if text == "clean":
        return "none", None
    matched = _SCENARIO_RE.fullmatch(text)
    if matched:
        return "stealth", _parse_number(matched.group("z"))
    raise ValueError("场景标签必须为 clean 或形如 z0 / z4 / z0p5")


def run_name(condition: GateCondition, scenario: str, seed: int) -> str:
    return f"{condition.label}_{scenario}_s{seed}"


def build_command(
    condition: GateCondition,
    scenario: str,
    seed: int,
    threads: int,
    results_dir: str,
    name: str,
    *,
    rounds: int = 20,
    local_epochs: int = 1,
    max_train_samples: int = 12000,
    max_test_samples: int = 2000,
    overwrite: bool = True,
) -> list[str]:
    attack, z = parse_scenario(scenario)
    command = [
        sys.executable, "-m", "src.train",
        "--dataset", "cifar10",
        "--partition", "dirichlet", "--dirichlet-alpha", "0.5",
        "--num-clients", "8",
        "--malicious-clients", "0" if attack == "none" else "2",
        "--sample-rate", "1.0",
        "--max-train-samples", str(max_train_samples), "--max-test-samples", str(max_test_samples),
        "--attack", attack,
        "--aggregation", "fedtrust",
        "--kd", str(condition.kd),
        "--vote-cos-threshold", str(condition.vote_cos_threshold if condition.use_votes else 0.5),
        "--ft-votes" if condition.use_votes else "--no-ft-votes",
        "--ft-fallback", condition.fallback_policy,
        "--rounds", str(rounds), "--local-epochs", str(local_epochs), "--batch-size", "64",
        "--lr", "0.01", "--device", "cpu", "--seed", str(seed),
        "--torch-threads", str(threads),
        "--results-dir", results_dir, "--run-name", name,
    ]
    if z is not None:
        command += ["--stealth-z", str(z), "--stealth-budget-quantile", "0.5"]
    if overwrite:
        command += ["--overwrite"]
    return command


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FedTrust-Agg 的投票阈值 / kd / 禁用投票诊断（仅 CIFAR-10 同预算训练）"
    )
    parser.add_argument(
        "--conditions", nargs="+", required=True,
        help="条件标签，如 votes0p25_kd2p5、novotes_kd1p0",
    )
    parser.add_argument("--scenarios", nargs="+", default=["clean", "z0", "z4"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--results-dir", default="results/a_ft_gate")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1, help="每个训练进程的 PyTorch CPU 线程数")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--max-train-samples", type=int, default=12000)
    parser.add_argument("--max-test-samples", type=int, default=2000)
    parser.add_argument("--overwrite", action="store_true", help="重跑已有 summary.json 的实验")
    args = parser.parse_args(argv)
    if args.rounds < 1 or args.local_epochs < 1:
        parser.error("--rounds 和 --local-epochs 必须 >= 1")
    if args.max_train_samples < 0 or args.max_test_samples < 0:
        parser.error("--max-train-samples 和 --max-test-samples 必须 >= 0")
    if args.workers < 1 or args.threads < 1:
        parser.error("--workers 和 --threads 必须为正整数")
    try:
        conditions = [parse_condition(label) for label in args.conditions]
        scenarios = [(label, *parse_scenario(label)) for label in args.scenarios]
    except ValueError as exc:
        parser.error(str(exc))
    if len({c.label for c in conditions}) != len(conditions):
        parser.error("--conditions 不能包含重复标签")
    if len({label.strip().lower() for label in args.scenarios}) != len(args.scenarios):
        parser.error("--scenarios 不能包含重复标签")
    if not scenarios:
        parser.error("--scenarios 不能为空")
    args.conditions = conditions
    args.scenarios = scenarios
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results_root = Path(args.results_dir)
    if not results_root.is_absolute():
        results_root = ROOT / results_root
    results_root.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[GateCondition, str, int, str, Path]] = []
    for condition in args.conditions:
        for scenario, _attack, _z in args.scenarios:
            for seed in args.seeds:
                name = run_name(condition, scenario, seed)
                run_dir = results_root / name
                if (run_dir / "summary.json").exists() and not args.overwrite:
                    print(f"[skip] {name} 已有 summary.json", flush=True)
                    continue
                jobs.append((condition, scenario, seed, name, run_dir))

    manifest = {
        "conditions": [asdict(c) for c in args.conditions],
        "scenarios": [
            {"label": label, "attack": attack, "stealth_z": z}
            for label, attack, z in args.scenarios
        ],
        "seeds": args.seeds,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "max_train_samples": args.max_train_samples,
        "max_test_samples": args.max_test_samples,
        "workers": args.workers,
        "threads": args.threads,
    }
    (results_root / "gate_diagnostic_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[grid] jobs={len(jobs)} workers={args.workers} conditions={len(args.conditions)}", flush=True)

    def run_one(job: tuple[GateCondition, str, int, str, Path]) -> tuple[str, int]:
        condition, scenario, seed, name, run_dir = job
        run_dir.mkdir(parents=True, exist_ok=True)
        command = build_command(
            condition, scenario, seed, args.threads, str(results_root), name,
            rounds=args.rounds, local_epochs=args.local_epochs,
            max_train_samples=args.max_train_samples, max_test_samples=args.max_test_samples,
            # 外层已负责跳过已完成目录；新目录里先写 train.log，因此这里交给
            # src.train 的 --overwrite 处理部分结果目录。
            overwrite=True,
        )
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        # 每个进程只用一个计算线程，避免多进程并发时 BLAS/OpenMP 过度订阅。
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = str(args.threads)
        print(f"[start] {name}", flush=True)
        with (run_dir / "train.log").open("w", encoding="utf-8") as log:
            log.write("$ " + subprocess.list2cmdline(command) + "\n\n")
            log.flush()
            completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        print(f"[done] {name} code={completed.returncode}", flush=True)
        if completed.returncode != 0:
            raise RuntimeError(f"{name} 退出码 {completed.returncode}；见 {run_dir / 'train.log'}")
        return name, completed.returncode

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, job): job[3] for job in jobs}
        for future in as_completed(futures):
            name = futures[future]
            try:
                future.result()
            except Exception as exc:  # 收完其余任务后再统一失败退出
                failures.append(f"{name}: {exc}")
                print(f"[fail] {failures[-1]}", flush=True)
    print(f"[summary] finished={len(jobs) - len(failures)} total={len(jobs)} failed={len(failures)}", flush=True)
    for failure in failures:
        print(f"[failure] {failure}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
