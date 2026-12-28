"""服务器端聚合：FedAvg、Median、Trimmed Mean、Multi-Krum 与 FedTrust-Agg。

FedTrust-Agg 依据课程已有流程图实现，并对原图中两处不完整的记号作了明确约定：
1. 通道 A 的余弦参考向量取裁剪后更新的几何中位数 geoMed；
2. “票数”取与本客户端余弦相似度不低于 vote_cos_threshold 的客户端数量（含自己）。
完整公式见 README 的“FedTrust-Agg 实现约定”。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

EPS = 1e-12

DIAGNOSTIC_FIELDS = [
    "client_id",
    "norm_raw",
    "norm_used",
    "cos_ref",
    "distance",
    "votes",
    "vote_ok",
    "distance_ok",
    "pre_fallback_candidate",
    "in_candidates",
    "consistency",
    "reputation",
    "agg_weight",
    "flagged",
    "fallback_used",
]


@dataclass
class AggregationResult:
    delta: torch.Tensor
    diagnostics: list[dict]


def clip_by_median_norm(deltas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """C_t = median(||Δ_i||_2)；Δ~_j = Δ_j * min(1, C_t / ||Δ_j||_2)。"""
    raw_norms = deltas.norm(p=2, dim=1)
    # torch.median 对偶数个元素取较小中位数；这里按通常定义对两个中位数取平均。
    threshold = raw_norms.quantile(0.5)
    factors = torch.clamp(threshold / torch.clamp_min(raw_norms, EPS), max=1.0)
    return deltas * factors[:, None], raw_norms, threshold


def geometric_median(points: torch.Tensor, max_iter: int = 30, tol: float = 1e-6) -> torch.Tensor:
    """Weiszfeld 迭代求几何中位数；数据量很小，直接在 CPU float32 上迭代。"""
    if points.shape[0] == 0:
        raise ValueError("points 不能为空")
    if points.shape[0] == 1:
        return points[0].clone()
    center = points.median(dim=0).values
    for _ in range(max_iter):
        distances = (points - center).norm(p=2, dim=1)
        if bool((distances < 1e-12).any()):
            # 迭代点落在某个样本上时，直接返回最近样本；课程场景下足够稳定。
            return points[int(distances.argmin())].clone()
        inverse = 1.0 / distances
        new_center = (points * inverse[:, None]).sum(dim=0) / inverse.sum()
        if float((new_center - center).norm()) <= tol * max(1.0, float(center.norm())):
            return new_center
        center = new_center
    return center


def _cosine_to_vector(deltas: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    numerator = deltas @ vector
    denominator = torch.clamp_min(deltas.norm(p=2, dim=1), EPS) * torch.clamp_min(vector.norm(p=2), EPS)
    return numerator / denominator


def _pairwise_cosine(deltas: torch.Tensor) -> torch.Tensor:
    unit = deltas / torch.clamp_min(deltas.norm(p=2, dim=1, keepdim=True), EPS)
    return unit @ unit.T


def _weighted_mean(deltas: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    weights = torch.clamp_min(weights.to(dtype=deltas.dtype), 0.0)
    total = weights.sum()
    if float(total) <= 0.0:
        weights = torch.full_like(weights, 1.0 / len(weights))
    else:
        weights = weights / total
    return (deltas * weights[:, None]).sum(dim=0), weights


def _blank_diagnostic(client_id: int, norm_raw: float) -> dict:
    return {
        "client_id": int(client_id),
        "norm_raw": float(norm_raw),
        "norm_used": None,
        "cos_ref": None,
        "distance": None,
        "votes": None,
        "vote_ok": None,
        "distance_ok": None,
        "pre_fallback_candidate": None,
        "in_candidates": None,
        "consistency": None,
        "reputation": None,
        "agg_weight": None,
        "flagged": None,
        "fallback_used": None,
    }


class Aggregator:
    """在线聚合器。

    client_ids 只用于把本轮更新映射到信誉数组；不会接触恶意客户端标签。
    """

    METHODS = {"fedavg", "median", "trimmed_mean", "multi_krum", "fedtrust"}
    FALLBACK_POLICIES = {"top_half", "all"}

    def __init__(
        self,
        method: str,
        num_clients: int,
        *,
        trim_ratio: float = 0.2,
        krum_f: Optional[int] = None,
        known_malicious: int = 0,
        preclip: bool = False,
        vote_cos_threshold: float = 0.5,
        kd: float = 2.5,
        temperature: float = 0.2,
        reputation_lambda: float = 0.7,
        use_clip: bool = True,
        use_votes: bool = True,
        fallback_policy: str = "top_half",
        geo_iters: int = 30,
    ) -> None:
        if method not in self.METHODS:
            raise ValueError(f"未知聚合方法: {method}")
        if temperature <= 0.0:
            raise ValueError("temperature 必须大于 0")
        if not 0.0 <= reputation_lambda <= 1.0:
            raise ValueError("reputation_lambda 必须在 [0,1] 内")
        if not 0.0 <= trim_ratio < 0.5:
            raise ValueError("trim_ratio 必须在 [0,0.5) 内")
        if fallback_policy not in self.FALLBACK_POLICIES:
            raise ValueError(f"未知候选回退策略: {fallback_policy}")
        self.method = method
        self.num_clients = int(num_clients)
        self.trim_ratio = float(trim_ratio)
        self.krum_f = krum_f
        self.known_malicious = int(known_malicious)
        self.preclip = bool(preclip)
        self.vote_cos_threshold = float(vote_cos_threshold)
        self.kd = float(kd)
        self.temperature = float(temperature)
        self.reputation_lambda = float(reputation_lambda)
        self.use_clip = bool(use_clip)
        self.use_votes = bool(use_votes)
        self.fallback_policy = fallback_policy
        self.geo_iters = int(geo_iters)
        self.reputation = torch.ones(self.num_clients, dtype=torch.float32)

    def aggregate(
        self,
        client_ids: Sequence[int],
        deltas: torch.Tensor,
        sample_counts: Sequence[int],
    ) -> AggregationResult:
        ids = [int(i) for i in client_ids]
        if len(ids) == 0:
            raise ValueError("本轮没有客户端更新")
        if len(ids) != len(set(ids)):
            raise ValueError("client_ids 出现重复")
        if any(i < 0 or i >= self.num_clients for i in ids):
            raise IndexError("client_id 超出 num_clients 范围")
        if deltas.ndim != 2 or deltas.shape[0] != len(ids):
            raise ValueError("deltas 形状必须为 [本轮客户端数, 参数展平维度]")
        deltas = deltas.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(deltas).all()):
            raise ValueError("上传的模型更新中出现 NaN/Inf，已中止本轮")
        counts = torch.as_tensor(sample_counts, dtype=torch.float32)
        if counts.shape != (len(ids),):
            raise ValueError("sample_counts 长度必须与客户端数一致")

        raw_norms = deltas.norm(p=2, dim=1)
        diagnostics = [_blank_diagnostic(client_id, norm) for client_id, norm in zip(ids, raw_norms.tolist())]

        if self.method == "fedtrust":
            return self._aggregate_fedtrust(ids, deltas, raw_norms, diagnostics)

        work = deltas
        if self.preclip:
            work, _, _ = clip_by_median_norm(work)
        for diagnostic, vector in zip(diagnostics, work):
            diagnostic["norm_used"] = float(vector.norm())
        for diagnostic, raw_norm in zip(diagnostics, raw_norms.tolist()):
            diagnostic["norm_raw"] = float(raw_norm)

        if self.method == "fedavg":
            aggregated, weights = _weighted_mean(work, counts)
            for diagnostic, weight in zip(diagnostics, weights.tolist()):
                diagnostic["agg_weight"] = float(weight)
            return AggregationResult(aggregated, diagnostics)

        if self.method == "median":
            return AggregationResult(work.quantile(0.5, dim=0), diagnostics)

        if self.method == "trimmed_mean":
            m = len(work)
            trim = min(int(m * self.trim_ratio), (m - 1) // 2)
            kept = m - 2 * trim
            if trim == 0:
                aggregated = work.mean(dim=0)
            else:
                aggregated = work.sort(dim=0).values[trim : trim + kept].mean(dim=0)
            return AggregationResult(aggregated, diagnostics)

        if self.method == "multi_krum":
            return self._aggregate_multi_krum(work, diagnostics)

        raise AssertionError("unreachable")

    def _aggregate_multi_krum(self, work: torch.Tensor, diagnostics: list[dict]) -> AggregationResult:
        m = len(work)
        f = self.known_malicious if self.krum_f is None else self.krum_f
        f = max(0, min(int(f), m - 1))
        if m == 1:
            winners = torch.tensor([0], dtype=torch.long)
        else:
            # 用 Gram 矩阵计算成对平方欧氏距离，避免构造 [m,m,d] 张量。
            squared_norms = (work * work).sum(dim=1)
            squared_distances = torch.clamp_min(
                squared_norms[:, None] + squared_norms[None, :] - 2.0 * (work @ work.T), 0.0
            )
            squared_distances.fill_diagonal_(float("inf"))
            neighbors = min(m - 1, max(1, m - f - 2))
            scores = squared_distances.topk(neighbors, dim=1, largest=False).values.sum(dim=1)
            selected_count = min(m, max(1, m - f - 2))
            winners = torch.topk(-scores, selected_count).indices
        aggregated = work[winners].mean(dim=0)
        for index in winners.tolist():
            diagnostics[index]["in_candidates"] = True
            diagnostics[index]["agg_weight"] = 1.0 / len(winners)
        return AggregationResult(aggregated, diagnostics)

    def _aggregate_fedtrust(
        self,
        ids: list[int],
        deltas: torch.Tensor,
        raw_norms: torch.Tensor,
        diagnostics: list[dict],
    ) -> AggregationResult:
        m = len(ids)
        work = deltas
        if self.use_clip:
            work, _, _ = clip_by_median_norm(work)
        center = geometric_median(work, max_iter=self.geo_iters)
        cos_ref = _cosine_to_vector(work, center)
        distances = (work - center).norm(p=2, dim=1)
        median_distance = distances.quantile(0.5)
        mad = (distances - median_distance).abs().quantile(0.5)
        distance_threshold = median_distance + self.kd * 1.4826 * mad

        pairwise = _pairwise_cosine(work)
        votes = (pairwise >= self.vote_cos_threshold).sum(dim=0).to(torch.float32)
        vote_ok = votes >= (m / 2.0) if self.use_votes else torch.ones(m, dtype=torch.bool)
        distance_ok = distances <= distance_threshold + EPS
        pre_fallback_candidates = vote_ok & distance_ok
        candidates = pre_fallback_candidates.clone()

        median_for_scale = torch.where(
            median_distance > EPS, median_distance, torch.ones_like(median_distance)
        )
        consistency = 0.5 * (1.0 + cos_ref) / 2.0 + 0.5 * torch.exp(-distances / median_for_scale)

        fallback_used = not bool(candidates.any())
        if fallback_used:
            if self.fallback_policy == "all":
                # 消融：正常门控无候选时保留全部上传更新，隔离 top-half
                # consistency 回退本身对诚实参与率和准确率的影响。
                candidates = torch.ones(m, dtype=torch.bool)
            else:
                keep = min(m, int(math.ceil(m / 2.0)))
                top = torch.topk(consistency, keep).indices
                candidates = torch.zeros(m, dtype=torch.bool)
                candidates[top] = True

        old_reputation = self.reputation[ids].clone()
        accepted_score = torch.where(candidates, consistency, torch.zeros_like(consistency))
        new_reputation = (
            self.reputation_lambda * old_reputation
            + (1.0 - self.reputation_lambda) * accepted_score
        )
        self.reputation[ids] = new_reputation

        best_score = consistency[candidates].max()
        logits = new_reputation * torch.exp((consistency - best_score) / self.temperature)
        weights = torch.where(candidates, logits, torch.zeros_like(logits))
        if float(weights.sum()) <= EPS:
            weights = candidates.to(torch.float32)
        weights = weights / weights.sum()
        aggregated = (weights[:, None] * work).sum(dim=0)

        for i, diagnostic in enumerate(diagnostics):
            diagnostic.update(
                {
                    "norm_raw": float(raw_norms[i]),
                    "norm_used": float(work[i].norm()),
                    "cos_ref": float(cos_ref[i]),
                    "distance": float(distances[i]),
                    "votes": float(votes[i]),
                    "vote_ok": bool(vote_ok[i]),
                    "distance_ok": bool(distance_ok[i]),
                    "pre_fallback_candidate": bool(pre_fallback_candidates[i]),
                    "in_candidates": bool(candidates[i]),
                    "consistency": float(consistency[i]),
                    "reputation": float(new_reputation[i]),
                    "agg_weight": float(weights[i]),
                    "flagged": bool(not candidates[i]),
                    "fallback_used": bool(fallback_used),
                }
            )
        return AggregationResult(aggregated, diagnostics)
