"""CIFAR-10 / 合成图像数据、Dirichlet 划分、客户端投毒视图。

只依赖 torch 和标准库。CIFAR-10 使用官网 Python batches 格式，不需要 torchvision。
"""

from __future__ import annotations

import math
import pickle
import random
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch.utils.data import Dataset

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def load_cifar10(root: str | Path):
    """读取 CIFAR-10，返回 uint8 的 NCHW 图像张量和 long 标签。

    期望目录（任一即可）：
      <root>/cifar-10-batches-py/data_batch_1 ... data_batch_5, test_batch
      <root>/data_batch_1 ... data_batch_5, test_batch
    """
    root = Path(root)
    candidates = (root / "cifar-10-batches-py", root)
    batch_dir = next(
        (p for p in candidates if (p / "data_batch_1").is_file() and (p / "test_batch").is_file()),
        None,
    )
    if batch_dir is None:
        raise FileNotFoundError(
            "未找到 CIFAR-10 batches。\n"
            f"期望文件：{root / 'cifar-10-batches-py' / 'data_batch_1'}\n"
            "请从 https://www.cs.toronto.edu/~kriz/cifar.html 下载 CIFAR-10 python 版本，\n"
            "把 cifar-10-batches-py 文件夹放到 data/cifar10/ 下。"
        )

    def read_batch(path: Path):
        with path.open("rb") as file:
            batch = pickle.load(file, encoding="bytes")
        images = torch.from_numpy(batch[b"data"].reshape(-1, 3, 32, 32).copy())
        labels = torch.tensor(batch[b"labels"], dtype=torch.long)
        return images, labels

    train_parts = [read_batch(batch_dir / f"data_batch_{i}") for i in range(1, 6)]
    train_images = torch.cat([part[0] for part in train_parts], dim=0)
    train_labels = torch.cat([part[1] for part in train_parts], dim=0)
    test_images, test_labels = read_batch(batch_dir / "test_batch")
    return train_images, train_labels, test_images, test_labels


def make_synthetic_images(
    n_train: int = 600,
    n_test: int = 200,
    num_classes: int = 10,
    seed: int = 1234,
):
    """仅用于检查代码能否跑通的彩色合成图像，不代表真实实验结果。"""
    generator = torch.Generator().manual_seed(seed)
    colors = torch.rand(num_classes, 3, generator=generator) * 0.60 + 0.20

    def split(size: int):
        labels = torch.arange(size, dtype=torch.long) % num_classes
        labels = labels[torch.randperm(size, generator=generator)]
        images = colors[labels][:, :, None, None].expand(-1, -1, 32, 32).clone()
        images = images + 0.18 * torch.randn(images.shape, generator=generator)
        images = (images.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        return images, labels

    train_images, train_labels = split(n_train)
    test_images, test_labels = split(n_test)
    return train_images, train_labels, test_images, test_labels


def load_images(
    dataset: str,
    data_dir: str | Path,
    seed: int = 0,
    max_train_samples: int = 0,
    max_test_samples: int = 0,
    synthetic_train: int = 600,
    synthetic_test: int = 200,
):
    if dataset == "cifar10":
        train_images, train_labels, test_images, test_labels = load_cifar10(data_dir)
    elif dataset == "synthetic":
        train_images, train_labels, test_images, test_labels = make_synthetic_images(
            n_train=synthetic_train, n_test=synthetic_test, seed=1234 + seed
        )
    else:
        raise ValueError(f"未知 dataset: {dataset}")

    generator = torch.Generator().manual_seed(seed)

    def cap(images, labels, limit):
        if limit and limit > 0 and limit < len(labels):
            indices = torch.randperm(len(labels), generator=generator)[:limit]
            return images[indices], labels[indices]
        return images, labels

    train_images, train_labels = cap(train_images, train_labels, max_train_samples)
    test_images, test_labels = cap(test_images, test_labels, max_test_samples)
    return train_images, train_labels, test_images, test_labels


class ArrayImageDataset(Dataset):
    """把 [0,1] 图像归一化后返回 (image, label)。"""

    def __init__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        mean: Sequence[float] = CIFAR_MEAN,
        std: Sequence[float] = CIFAR_STD,
    ) -> None:
        self.images = images
        self.labels = labels
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = self.images[index].to(torch.float32).div(255.0)
        image = (image - self.mean) / self.std
        return image, int(self.labels[index])


def add_trigger(
    normalized_image: torch.Tensor,
    mean: Sequence[float] = CIFAR_MEAN,
    std: Sequence[float] = CIFAR_STD,
    patch_size: int = 4,
    value: float = 1.0,
) -> torch.Tensor:
    """在归一化图像右下角覆盖 patch_size x patch_size 的白色方块。

    支持 [3,H,W] 或 [N,3,H,W]；触发值先在原始像素空间取 value，再按同一均值方差归一化。
    """
    mean_t = torch.as_tensor(mean, dtype=normalized_image.dtype, device=normalized_image.device)
    std_t = torch.as_tensor(std, dtype=normalized_image.dtype, device=normalized_image.device)
    fill = (value - mean_t) / std_t
    if normalized_image.ndim == 3:
        fill = fill.view(3, 1, 1)
    elif normalized_image.ndim == 4:
        fill = fill.view(1, 3, 1, 1)
    else:
        raise ValueError("normalized_image 必须是 [3,H,W] 或 [N,3,H,W]")
    out = normalized_image.clone()
    out[..., -patch_size:, -patch_size:] = fill
    return out


def normalize_test_images(
    images: torch.Tensor,
    mean: Sequence[float] = CIFAR_MEAN,
    std: Sequence[float] = CIFAR_STD,
) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return (images.to(torch.float32).div(255.0) - mean_t) / std_t


class ClientDataset(Dataset):
    """某个客户端的本地视图；投毒只发生在该客户端的本地副本上。"""

    def __init__(
        self,
        base: ArrayImageDataset,
        indices: Iterable[int],
        *,
        num_classes: int = 10,
        label_shift: int = 0,
        poison_ratio: float = 0.0,
        poison_target: int | None = None,
        patch_size: int = 4,
        poison_seed: int = 0,
    ) -> None:
        self.base = base
        self.indices = list(indices)
        self.num_classes = num_classes
        self.label_shift = label_shift
        self.poison_ratio = poison_ratio
        self.poison_target = poison_target
        self.patch_size = patch_size
        self.poison_seed = poison_seed
        self.base_mean = tuple(float(x) for x in base.mean.flatten().tolist())
        self.base_std = tuple(float(x) for x in base.std.flatten().tolist())

        self.poison_positions: set[int] = set()
        if poison_ratio > 0.0 and len(self.indices) > 0:
            if poison_target is None:
                raise ValueError("poison_ratio > 0 时必须设置 poison_target")
            count = max(1, int(round(len(self.indices) * min(poison_ratio, 1.0))))
            positions = list(range(len(self.indices)))
            random.Random(poison_seed).shuffle(positions)
            self.poison_positions = set(positions[:count])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        image, label = self.base[self.indices[position]]
        if position in self.poison_positions:
            image = add_trigger(
                image,
                mean=self.base_mean,
                std=self.base_std,
                patch_size=self.patch_size,
            )
            label = int(self.poison_target)
        elif self.label_shift:
            label = (int(label) + self.label_shift) % self.num_classes
        return image, int(label)


def dirichlet_partition(
    labels: Sequence[int],
    num_clients: int,
    alpha: float = 0.5,
    seed: int = 0,
) -> list[list[int]]:
    """按类别做 Dirichlet 划分；若出现空客户端，从最大客户端借一个样本。"""
    if alpha <= 0.0:
        raise ValueError("dirichlet alpha 必须大于 0")
    if num_clients <= 0 or len(labels) < num_clients:
        raise ValueError("样本数必须不少于客户端数且客户端数大于 0")
    rng = random.Random(seed)
    labels_list = [int(y) for y in labels]
    num_classes = max(labels_list) + 1
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    for class_id in range(num_classes):
        class_indices = [i for i, y in enumerate(labels_list) if y == class_id]
        if not class_indices:
            continue
        rng.shuffle(class_indices)
        weights = [rng.gammavariate(alpha, 1.0) for _ in range(num_clients)]
        total_weight = sum(weights)
        if total_weight <= 0.0:
            weights = [1.0] * num_clients
            total_weight = float(num_clients)
        raw = [w / total_weight * len(class_indices) for w in weights]
        counts = [math.floor(value) for value in raw]
        remainder = len(class_indices) - sum(counts)
        by_remainder = sorted(range(num_clients), key=lambda i: raw[i] - counts[i], reverse=True)
        for i in by_remainder[:remainder]:
            counts[i] += 1
        cursor = 0
        for i, count in enumerate(counts):
            client_indices[i].extend(class_indices[cursor : cursor + count])
            cursor += count

    for i in range(num_clients):
        while not client_indices[i]:
            donor = max(range(num_clients), key=lambda j: len(client_indices[j]))
            if len(client_indices[donor]) <= 1:
                raise ValueError("无法生成非空划分，请增加样本数或减少客户端数")
            moved = client_indices[donor].pop(rng.randrange(len(client_indices[donor])))
            client_indices[i].append(moved)
    return client_indices


def partition_data(
    labels: Sequence[int],
    num_clients: int,
    mode: str = "dirichlet",
    alpha: float = 0.5,
    seed: int = 0,
) -> list[list[int]]:
    if num_clients <= 0 or len(labels) < num_clients:
        raise ValueError("样本数必须不少于客户端数且客户端数大于 0")
    if mode == "dirichlet":
        return dirichlet_partition(labels, num_clients, alpha=alpha, seed=seed)
    if mode == "iid":
        rng = random.Random(seed)
        indices = list(range(len(labels)))
        rng.shuffle(indices)
        sizes = [len(indices) // num_clients + (1 if i < len(indices) % num_clients else 0) for i in range(num_clients)]
        parts, cursor = [], 0
        for size in sizes:
            parts.append(indices[cursor : cursor + size])
            cursor += size
        return parts
    raise ValueError(f"未知划分方式: {mode}")
