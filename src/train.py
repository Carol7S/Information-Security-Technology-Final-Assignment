"""FedTrust-Agg 最小联邦投毒/防御实验入口。

用法示例见项目 README.md。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .aggregation import Aggregator, DIAGNOSTIC_FIELDS
from .attacks import (
    mimic_update,
    shadow_update,
    tamper_update,
    update_visibility_metrics,
)
from .data import (
    CIFAR_MEAN,
    CIFAR_STD,
    ArrayImageDataset,
    ClientDataset,
    add_trigger,
    load_images,
    normalize_test_images,
    partition_data,
)
from .models import SmallCNN

METRIC_FIELDS = [
    "round",
    "test_acc",
    "asr",
    "train_loss",
    "elapsed_sec",
    "num_selected",
    "flagged_rate_malicious",
    "flagged_rate_benign",
    "pre_fallback_candidate_rate_malicious",
    "pre_fallback_candidate_rate_benign",
    "fallback_used",
    "malicious_weight_share",
    "malicious_norm_ratio",
    "malicious_cos_honest_mean",
    "malicious_max_benign_cos",
]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FedTrust-Agg 最小联邦学习投毒/防御实验",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    data = parser.add_argument_group("数据与划分")
    data.add_argument("--dataset", choices=["cifar10", "synthetic"], default="cifar10")
    data.add_argument("--data-dir", default="data/cifar10", help="CIFAR-10 解压目录")
    data.add_argument("--partition", choices=["dirichlet", "iid"], default="dirichlet")
    data.add_argument("--dirichlet-alpha", type=float, default=0.5)
    data.add_argument("--num-clients", type=int, default=6)
    data.add_argument("--sample-rate", type=float, default=1.0, help="每轮随机参与的客户端比例")
    data.add_argument("--max-train-samples", type=int, default=0, help="0 表示使用全部训练样本")
    data.add_argument("--max-test-samples", type=int, default=0, help="0 表示使用全部测试样本")
    data.add_argument("--synthetic-train", type=int, default=600, help="仅 synthetic 模式生效")
    data.add_argument("--synthetic-test", type=int, default=200, help="仅 synthetic 模式生效")

    attack = parser.add_argument_group("威胁场景")
    attack.add_argument(
        "--attack",
        choices=["none", "label_flip", "update", "backdoor", "stealth", "mimic"],
        default="none",
    )
    attack.add_argument("--malicious-clients", type=int, default=1, help="取编号最大的 k 个客户端")
    attack.add_argument("--label-flip-shift", type=int, default=1, help="标签 y -> (y + shift) mod 10")
    attack.add_argument("--update-mode", choices=["scale", "sign_flip", "noise"], default="scale")
    attack.add_argument("--update-scale", type=float, default=5.0)
    attack.add_argument("--noise-scale", type=float, default=1.0)
    attack.add_argument("--backdoor-target", type=int, default=0)
    attack.add_argument("--backdoor-ratio", type=float, default=0.3, help="恶意客户端本地被投毒样本比例")
    attack.add_argument("--backdoor-patch", type=int, default=4, help="右下角白色方块边长")
    attack.add_argument("--backdoor-update-scale", type=float, default=1.0)
    attack.add_argument(
        "--stealth-z",
        type=float,
        default=1.0,
        help="shadow 攻击沿诚实更新标准差方向的系数；仅 --attack stealth 生效",
    )
    attack.add_argument(
        "--stealth-budget-quantile",
        type=float,
        default=0.5,
        help="shadow 攻击范数预算：诚实原始更新范数的该分位数（0.5 即中位数）",
    )

    train = parser.add_argument_group("本地训练")
    train.add_argument("--rounds", type=int, default=20)
    train.add_argument("--local-epochs", type=int, default=2)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--lr", type=float, default=0.01)
    train.add_argument("--momentum", type=float, default=0.9)
    train.add_argument("--weight-decay", type=float, default=5e-4)
    train.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--num-workers", type=int, default=0)
    train.add_argument("--torch-threads", type=int, default=0, help="0 表示沿用 PyTorch 默认线程数")

    agg = parser.add_argument_group("聚合与防御")
    agg.add_argument(
        "--aggregation",
        choices=["fedavg", "median", "trimmed_mean", "multi_krum", "fedtrust"],
        default="fedavg",
    )
    agg.add_argument("--preclip", action="store_true", help="对所有非 FedTrust 基线先做中位数范数裁剪")
    agg.add_argument("--trim-ratio", type=float, default=0.2)
    agg.add_argument("--krum-f", type=int, default=-1, help="-1 表示复用 --malicious-clients")
    agg.add_argument("--vote-cos-threshold", type=float, default=0.5, help="FedTrust 成对余弦投票阈值")
    agg.add_argument("--kd", type=float, default=2.5, help="FedTrust 距离阈值的 MAD 系数")
    agg.add_argument("--temperature", type=float, default=0.2, help="FedTrust 置信度权重温度")
    agg.add_argument("--reputation-lambda", type=float, default=0.7)
    agg.add_argument("--ft-clip", action=argparse.BooleanOptionalAction, default=True)
    agg.add_argument("--ft-votes", action=argparse.BooleanOptionalAction, default=True)
    agg.add_argument(
        "--ft-fallback",
        choices=["top_half", "all"],
        default="top_half",
        help="FedTrust 正常候选为空时的回退：top_half=按 consistency 取前一半；all=全部参与",
    )
    agg.add_argument("--geo-iters", type=int, default=30)

    out = parser.add_argument_group("输出")
    out.add_argument("--results-dir", default="results/runs")
    out.add_argument("--run-name", default="", help="留空则自动生成带时间戳的名称")
    out.add_argument("--overwrite", action="store_true", help="允许覆盖已有 run 目录中的结果")
    out.add_argument("--save-model", action="store_true", help="保存最后一轮全局模型参数")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if args.rounds < 1 or args.local_epochs < 1 or args.batch_size < 1:
        raise ValueError("rounds、local_epochs、batch_size 必须 >= 1")
    if args.torch_threads < 0:
        raise ValueError("torch_threads 必须 >= 0")
    if args.num_clients < 2:
        raise ValueError("联邦训练至少需要 2 个客户端")
    if not 0.0 < args.sample_rate <= 1.0:
        raise ValueError("sample_rate 必须在 (0,1] 内")
    if args.attack == "none":
        args.malicious_clients = 0
    if args.attack != "none" and args.malicious_clients < 1:
        raise ValueError("启用攻击时 malicious_clients 必须 >= 1")
    if args.malicious_clients >= args.num_clients:
        raise ValueError("恶意客户端数必须小于总客户端数")
    if args.attack == "backdoor" and not 0.0 < args.backdoor_ratio <= 1.0:
        raise ValueError("backdoor_ratio 必须在 (0,1] 内")
    if args.backdoor_patch < 1 or args.backdoor_patch > 32:
        raise ValueError("backdoor_patch 必须在 1 到 32 之间")
    if not (args.stealth_z >= 0.0 and abs(args.stealth_z) != float("inf")):
        raise ValueError("stealth_z 必须是有限且 >= 0 的数")
    if not 0.0 < args.stealth_budget_quantile <= 1.0:
        raise ValueError("stealth_budget_quantile 必须在 (0,1] 内")
    if args.attack in ("stealth", "mimic"):
        selected_floor = max(1, int(round(args.num_clients * args.sample_rate)))
        if selected_floor <= args.malicious_clients:
            raise ValueError("stealth/mimic 每轮至少需要选中 1 个诚实客户端，请提高 sample_rate 或减少恶意客户端")
    if args.aggregation == "multi_krum":
        krum_f = args.malicious_clients if args.krum_f < 0 else args.krum_f
        if krum_f >= args.num_clients:
            raise ValueError("krum_f 必须小于本轮可参与的最大客户端数")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 --device cuda，但当前 PyTorch 未检测到 CUDA")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def model_parameter_vector(model: nn.Module) -> torch.Tensor:
    return torch.cat([parameter.detach().float().reshape(-1).cpu() for parameter in model.parameters()])


def add_vector_to_model(model: nn.Module, vector: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            count = parameter.numel()
            chunk = vector[offset : offset + count].view_as(parameter).to(
                device=parameter.device, dtype=parameter.dtype
            )
            parameter.add_(chunk)
            offset += count
    if offset != vector.numel():
        raise RuntimeError("聚合向量长度与模型参数数量不一致")


def train_local(
    model: nn.Module,
    dataset,
    args: argparse.Namespace,
    device: torch.device,
    round_index: int,
    client_id: int,
) -> float:
    model.train()
    generator = torch.Generator().manual_seed(args.seed + round_index * 1009 + client_id * 97)
    loader = DataLoader(
        dataset,
        batch_size=min(args.batch_size, len(dataset)),
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
    )
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    loss_sum, seen = 0.0, 0
    for _ in range(args.local_epochs):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels)
            seen += len(labels)
    return loss_sum / max(seen, 1)


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> float:
    model.eval()
    correct = 0
    for start in range(0, len(labels), batch_size):
        logits = model(images[start : start + batch_size].to(device))
        correct += int((logits.argmax(dim=1).cpu() == labels[start : start + batch_size]).sum())
    return correct / max(len(labels), 1)


@torch.no_grad()
def evaluate_asr(
    model: nn.Module,
    triggered_images: torch.Tensor,
    clean_labels: torch.Tensor,
    target: int,
    device: torch.device,
    batch_size: int = 512,
) -> float:
    """只在原始标签不等于目标类的样本上统计被误判为目标类的比例。"""
    model.eval()
    mask = clean_labels != target
    images = triggered_images[mask]
    labels = clean_labels[mask]
    if len(labels) == 0:
        return float("nan")
    hits = 0
    for start in range(0, len(labels), batch_size):
        logits = model(images[start : start + batch_size].to(device))
        hits += int((logits.argmax(dim=1).cpu() == target).sum())
    return hits / len(labels)


def select_clients(
    num_clients: int,
    sample_rate: float,
    seed: int,
    round_index: int,
) -> list[int]:
    if sample_rate >= 1.0:
        return list(range(num_clients))
    count = max(1, int(round(num_clients * sample_rate)))
    generator = random.Random(seed + 7919 * round_index)
    return sorted(generator.sample(range(num_clients), count))


def prepare_run_dir(args: argparse.Namespace) -> Path:
    if not args.run_name:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.run_name = f"{stamp}_{args.dataset}_{args.attack}_{args.aggregation}_seed{args.seed}"
    run_dir = Path(args.results_dir) / args.run_name
    if run_dir.exists() and any(run_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"结果目录非空：{run_dir}\n使用 --overwrite 或换一个 --run-name。")
        # 避免上一轮留下的可选产物误导本次实验（例如本次未加 --save-model 却仍有旧模型）。
        for filename in ("config.json", "metrics.csv", "diagnostics.csv", "summary.json", "global_model.pt"):
            artifact = run_dir / filename
            if artifact.is_file():
                artifact.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    validate_args(args)
    set_seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    device = resolve_device(args.device)
    run_dir = prepare_run_dir(args)
    started = time.perf_counter()

    train_images, train_labels, test_images, test_labels = load_images(
        args.dataset,
        args.data_dir,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
        synthetic_train=args.synthetic_train,
        synthetic_test=args.synthetic_test,
    )
    base_train = ArrayImageDataset(train_images, train_labels)
    partitions = partition_data(
        train_labels.tolist(),
        num_clients=args.num_clients,
        mode=args.partition,
        alpha=args.dirichlet_alpha,
        seed=args.seed,
    )
    malicious_ids = set(range(args.num_clients - args.malicious_clients, args.num_clients))

    client_datasets = []
    for client_id, indices in enumerate(partitions):
        is_malicious = client_id in malicious_ids
        label_shift = args.label_flip_shift if is_malicious and args.attack == "label_flip" else 0
        poison_ratio = args.backdoor_ratio if is_malicious and args.attack == "backdoor" else 0.0
        poison_target = args.backdoor_target if poison_ratio > 0.0 else None
        client_datasets.append(
            ClientDataset(
                base_train,
                indices,
                num_classes=10,
                label_shift=label_shift,
                poison_ratio=poison_ratio,
                poison_target=poison_target,
                patch_size=args.backdoor_patch,
                poison_seed=args.seed * 100 + client_id,
            )
        )

    clean_test_images = normalize_test_images(test_images, CIFAR_MEAN, CIFAR_STD)
    triggered_test_images = None
    if args.attack == "backdoor":
        triggered_test_images = add_trigger(
            clean_test_images,
            mean=CIFAR_MEAN,
            std=CIFAR_STD,
            patch_size=args.backdoor_patch,
        )

    model = SmallCNN(num_classes=10).to(device)
    aggregator = Aggregator(
        args.aggregation,
        args.num_clients,
        trim_ratio=args.trim_ratio,
        krum_f=None if args.krum_f < 0 else args.krum_f,
        known_malicious=args.malicious_clients,
        preclip=args.preclip,
        vote_cos_threshold=args.vote_cos_threshold,
        kd=args.kd,
        temperature=args.temperature,
        reputation_lambda=args.reputation_lambda,
        use_clip=args.ft_clip,
        use_votes=args.ft_votes,
        fallback_policy=args.ft_fallback,
        geo_iters=args.geo_iters,
    )

    # 配置、划分信息先落盘，方便复现实验。
    client_histograms = []
    for indices in partitions:
        counts = [0] * 10
        for index in indices:
            counts[int(train_labels[index])] += 1
        client_histograms.append(counts)
    config = vars(args).copy()
    config.update(
        {
            "malicious_ids": sorted(malicious_ids),
            "resolved_device": str(device),
            "num_train_samples": len(train_labels),
            "num_test_samples": len(test_labels),
            "client_label_histograms": client_histograms,
        }
    )
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metrics_path = run_dir / "metrics.csv"
    diagnostics_path = run_dir / "diagnostics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8-sig") as metrics_file, diagnostics_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as diagnostics_file:
        metrics_writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
        metrics_writer.writeheader()
        diagnostic_fields = ["round", "is_malicious"] + DIAGNOSTIC_FIELDS
        diagnostics_writer = csv.DictWriter(diagnostics_file, fieldnames=diagnostic_fields)
        diagnostics_writer.writeheader()

        print(
            f"[{args.run_name}] dataset={args.dataset} clients={args.num_clients} "
            f"attack={args.attack} aggregation={args.aggregation} seed={args.seed} device={device}"
        )
        for round_index in range(1, args.rounds + 1):
            round_started = time.perf_counter()
            selected_ids = select_clients(args.num_clients, args.sample_rate, args.seed, round_index)
            global_vector = model_parameter_vector(model)
            raw_deltas, losses = [], []

            for client_id in selected_ids:
                local_model = SmallCNN(num_classes=10).to(device)
                local_model.load_state_dict(model.state_dict())
                local_loss = train_local(
                    local_model,
                    client_datasets[client_id],
                    args,
                    device,
                    round_index,
                    client_id,
                )
                delta = model_parameter_vector(local_model) - global_vector
                raw_deltas.append(delta)
                losses.append(local_loss)

            # 先完成本轮所有客户端的本地训练，再施加更新篡改。stealth / mimic 需要
            # 同轮诚实客户端的原始更新作为白盒输入，因此不能在训练循环里逐份篡改。
            deltas = list(raw_deltas)
            malicious_positions = [
                index for index, client_id in enumerate(selected_ids) if client_id in malicious_ids
            ]
            benign_positions = [
                index for index, client_id in enumerate(selected_ids) if client_id not in malicious_ids
            ]
            if args.attack == "update":
                for position in malicious_positions:
                    deltas[position] = tamper_update(
                        raw_deltas[position],
                        mode=args.update_mode,
                        update_scale=args.update_scale,
                        noise_scale=args.noise_scale,
                    )
            elif args.attack == "backdoor" and args.backdoor_update_scale != 1.0:
                for position in malicious_positions:
                    deltas[position] = raw_deltas[position] * args.backdoor_update_scale
            elif args.attack in ("stealth", "mimic") and malicious_positions:
                if not benign_positions:
                    raise RuntimeError("stealth/mimic 需要本轮至少选中 1 个诚实客户端")
                honest_batch = torch.stack([raw_deltas[i] for i in benign_positions], dim=0)
                if args.attack == "stealth":
                    replacements = shadow_update(
                        honest_batch,
                        len(malicious_positions),
                        z=args.stealth_z,
                        budget_quantile=args.stealth_budget_quantile,
                    )
                else:
                    replacements = mimic_update(honest_batch, len(malicious_positions))
                for j, position in enumerate(malicious_positions):
                    deltas[position] = replacements[j]

            uploaded_deltas = torch.stack(deltas, dim=0)
            visibility = update_visibility_metrics(
                uploaded_deltas,
                [client_id in malicious_ids for client_id in selected_ids],
            )
            result = aggregator.aggregate(
                selected_ids,
                uploaded_deltas,
                [len(client_datasets[i]) for i in selected_ids],
            )
            add_vector_to_model(model, result.delta)

            test_acc = evaluate_accuracy(model, clean_test_images, test_labels, device)
            asr = None
            if args.attack == "backdoor":
                asr = evaluate_asr(
                    model,
                    triggered_test_images,
                    test_labels,
                    args.backdoor_target,
                    device,
                )

            flagged_malicious = flagged_benign = 0
            pre_candidate_malicious = pre_candidate_benign = 0
            malicious_selected = benign_selected = 0
            malicious_weight = 0.0
            weight_available = True
            flag_available = True
            pre_candidate_available = True
            fallback_available = True
            fallback_used = False
            for client_id, diagnostic in zip(selected_ids, result.diagnostics):
                is_malicious = client_id in malicious_ids
                if is_malicious:
                    malicious_selected += 1
                else:
                    benign_selected += 1
                if diagnostic["flagged"] is None:
                    flag_available = False
                if diagnostic["flagged"] is True:
                    if is_malicious:
                        flagged_malicious += 1
                    else:
                        flagged_benign += 1
                pre_candidate = diagnostic.get("pre_fallback_candidate")
                if pre_candidate is None:
                    pre_candidate_available = False
                elif pre_candidate is True:
                    if is_malicious:
                        pre_candidate_malicious += 1
                    else:
                        pre_candidate_benign += 1
                fallback = diagnostic.get("fallback_used")
                if fallback is None:
                    fallback_available = False
                elif fallback is True:
                    fallback_used = True
                if diagnostic["agg_weight"] is None:
                    weight_available = False
                elif is_malicious:
                    malicious_weight += float(diagnostic["agg_weight"])
                diagnostics_writer.writerow(
                    {"round": round_index, "is_malicious": is_malicious, **diagnostic}
                )

            elapsed = time.perf_counter() - round_started
            row = {
                "round": round_index,
                "test_acc": test_acc,
                "asr": asr,
                "train_loss": sum(losses) / max(len(losses), 1),
                "elapsed_sec": elapsed,
                "num_selected": len(selected_ids),
                "flagged_rate_malicious": (
                    flagged_malicious / malicious_selected
                    if flag_available and malicious_selected
                    else None
                ),
                "flagged_rate_benign": (
                    flagged_benign / benign_selected
                    if flag_available and benign_selected
                    else None
                ),
                "pre_fallback_candidate_rate_malicious": (
                    pre_candidate_malicious / malicious_selected
                    if pre_candidate_available and malicious_selected
                    else None
                ),
                "pre_fallback_candidate_rate_benign": (
                    pre_candidate_benign / benign_selected
                    if pre_candidate_available and benign_selected
                    else None
                ),
                "fallback_used": bool(fallback_used) if fallback_available else None,
                "malicious_weight_share": malicious_weight if weight_available else None,
                **visibility,
            }
            metrics_writer.writerow(row)
            metrics_file.flush()
            diagnostics_file.flush()
            asr_text = f"{asr:.4f}" if asr is not None else "-"
            visibility_text = ""
            if row["malicious_cos_honest_mean"] is not None:
                visibility_text = (
                    f" mal_cos={row['malicious_cos_honest_mean']:.3f}"
                    f" mal_norm_ratio={row['malicious_norm_ratio']:.3f}"
                )
            if row["flagged_rate_malicious"] is not None:
                visibility_text += (
                    f" mal_flagged={row['flagged_rate_malicious']:.3f}"
                    f" mal_weight={row['malicious_weight_share']:.3f}"
                )
            if row["fallback_used"] is not None:
                pre_malicious = row["pre_fallback_candidate_rate_malicious"]
                pre_text = f"{pre_malicious:.3f}" if pre_malicious is not None else "-"
                visibility_text += f" fallback={int(row['fallback_used'])} pre_cand_m={pre_text}"
            print(
                f"  round {round_index:02d}/{args.rounds} "
                f"acc={test_acc:.4f} asr={asr_text} loss={row['train_loss']:.4f} "
                f"time={elapsed:.1f}s{visibility_text}"
            )

    elapsed_total = time.perf_counter() - started
    # 重新读取本轮落盘的指标，计算摘要。
    with metrics_path.open("r", newline="", encoding="utf-8-sig") as file:
        metric_rows = list(csv.DictReader(file))
    def numeric_values(key):
        values = []
        for item in metric_rows:
            text = item.get(key, "")
            if text in ("", None):
                continue
            try:
                values.append(float(text))
            except ValueError:
                continue
        return values
    def mean_or_none(values):
        return sum(values) / len(values) if values else None
    def count_true(key):
        return sum(str(item.get(key, "")).strip().lower() in ("1", "true") for item in metric_rows)
    summary = {
        "run_name": args.run_name,
        "dataset": args.dataset,
        "attack": args.attack,
        "update_mode": args.update_mode if args.attack == "update" else None,
        "aggregation": args.aggregation,
        "seed": args.seed,
        "rounds": args.rounds,
        "clean_acc_final": float(metric_rows[-1]["test_acc"]),
        "asr_final": float(metric_rows[-1]["asr"]) if metric_rows[-1]["asr"] != "" else None,
        "mean_flagged_rate_malicious": mean_or_none(numeric_values("flagged_rate_malicious")),
        "mean_flagged_rate_benign": mean_or_none(numeric_values("flagged_rate_benign")),
        "mean_pre_fallback_candidate_rate_malicious": mean_or_none(
            numeric_values("pre_fallback_candidate_rate_malicious")
        ),
        "mean_pre_fallback_candidate_rate_benign": mean_or_none(
            numeric_values("pre_fallback_candidate_rate_benign")
        ),
        "fallback_rounds": count_true("fallback_used"),
        "mean_malicious_weight_share": mean_or_none(numeric_values("malicious_weight_share")),
        "mean_malicious_norm_ratio": mean_or_none(numeric_values("malicious_norm_ratio")),
        "mean_malicious_cos_honest_mean": mean_or_none(numeric_values("malicious_cos_honest_mean")),
        "mean_malicious_max_benign_cos": mean_or_none(numeric_values("malicious_max_benign_cos")),
        "duration_sec": elapsed_total,
        "args": vars(args),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.save_model:
        torch.save(model.state_dict(), run_dir / "global_model.pt")
    asr_summary = f"{summary['asr_final']:.4f}" if summary["asr_final"] is not None else "-"
    print(
        f"完成：clean_acc={summary['clean_acc_final']:.4f} asr={asr_summary} "
        f"总耗时={elapsed_total:.1f}s -> {run_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
