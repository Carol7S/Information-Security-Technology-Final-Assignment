"""把一次或多次 run 的 metrics.csv 画成干净准确率与 ASR 曲线。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_metrics(run_dir: str | Path):
    with (Path(run_dir) / "metrics.csv").open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    rounds = [int(row["round"]) for row in rows]
    accuracy = [float(row["test_acc"]) for row in rows]
    asr = [float(row["asr"]) if row["asr"] != "" else None for row in rows]
    return rounds, accuracy, asr


def main() -> int:
    parser = argparse.ArgumentParser(description="绘制 ACC / ASR 随通信轮数变化曲线")
    parser.add_argument("--runs", nargs="+", required=True, help="一个或多个 run 目录")
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--out", default="results/curves.png")
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    if args.labels is not None and len(args.labels) != len(args.runs):
        raise ValueError("--labels 数量必须与 --runs 一致")
    labels = args.labels or [Path(run).name for run in args.runs]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    has_asr = False
    for run, label in zip(args.runs, labels):
        rounds, accuracy, asr = read_metrics(run)
        axes[0].plot(rounds, accuracy, marker="o", markersize=3, label=label)
        valid = [(r, value) for r, value in zip(rounds, asr) if value is not None and value == value]
        if valid:
            has_asr = True
            axes[1].plot(
                [item[0] for item in valid],
                [item[1] for item in valid],
                marker="o",
                markersize=3,
                label=label,
            )

    axes[0].set_xlabel("Communication round")
    axes[0].set_ylabel("Clean test accuracy")
    axes[0].set_title("Clean accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Communication round")
    axes[1].set_ylabel("Attack success rate (ASR)")
    axes[1].set_title("Backdoor ASR (only for backdoor runs)")
    axes[1].grid(alpha=0.3)
    if has_asr:
        axes[1].legend(fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "No backdoor run selected", ha="center", va="center", transform=axes[1].transAxes)
    if args.title:
        fig.suptitle(args.title)
    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
