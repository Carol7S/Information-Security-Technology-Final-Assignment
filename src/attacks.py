"""恶意客户端对上传更新所做的数值篡改（标签/后门投毒见 data.ClientDataset）。

除已有 scale / sign_flip / noise 外，这里补充两类研究“隐蔽模型投毒”的更新构造：

* shadow_update：受 LIE 启发的均值-方差影子更新，按诚实更新的范数预算截断；
* mimic_update：协同客户端复制一个“最接近诚实多数”的良性客户端更新，不伪造方向。

两者都假定攻击者能看到同一轮诚实客户端提交的原始更新（白盒/全知仿真），
是为了压力测试聚合器而设置的强攻击者，不代表真实部署中攻击者必然具有该能力。
"""

from __future__ import annotations

import math

import torch

EPS = 1e-12


def tamper_update(
    delta: torch.Tensor,
    mode: str = "scale",
    update_scale: float = 5.0,
    noise_scale: float = 1.0,
) -> torch.Tensor:
    """对本地更新 Δ 做直接篡改。

    scale:     Δ -> s·Δ
    sign_flip: Δ -> -Δ
    noise:     Δ -> Δ + N(0, σ²I)，噪声 L2 范数约为 noise_scale·||Δ||
    """
    if mode == "scale":
        return delta * float(update_scale)
    if mode == "sign_flip":
        return -delta
    if mode == "noise":
        norm = float(delta.norm())
        if norm == 0.0 or not math.isfinite(norm):
            norm = 1.0
        std = float(noise_scale) * norm / math.sqrt(delta.numel())
        return delta + torch.randn_like(delta) * std
    raise ValueError(f"未知 update_mode: {mode}")


def _as_update_matrix(deltas: torch.Tensor, *, minimum_rows: int = 1) -> torch.Tensor:
    if not isinstance(deltas, torch.Tensor):
        raise TypeError("deltas 必须是 torch.Tensor")
    if deltas.ndim != 2 or deltas.shape[0] < minimum_rows or deltas.shape[1] < 1:
        raise ValueError(f"deltas 形状必须为 [至少 {minimum_rows} 行, 参数维度]")
    work = deltas.detach().to(device="cpu", dtype=torch.float32)
    if not bool(torch.isfinite(work).all()):
        raise ValueError("诚实客户端更新中包含 NaN/Inf")
    return work


@torch.no_grad()
def shadow_update(
    honest_deltas: torch.Tensor,
    num_attackers: int,
    *,
    z: float = 1.0,
    budget_quantile: float = 0.5,
) -> torch.Tensor:
    """构造范数有界的 LIE 风格影子更新（简化研究原型，不是 LIE 的等价复现）。

    对同轮诚实原始更新 H：
      mu = mean(H), sigma = std(H, unbiased=False)
      raw = mu + z * sigma
      budget = Quantile_q(||h||_2, h in H)
      delta_attack = raw * min(1, budget / ||raw||_2)

    所有恶意客户端上传同一向量，因此彼此余弦为 1；候选方向由诚实均值和
    逐坐标离散程度决定。z 控制向“诚实更新方差方向”偏移的强度，范数上限
    使单个恶意更新不超过诚实客户端的 q 分位范数，便于检验仅靠范数/方向
    能否识别它。这里没有实现 LIE 原文的检测阈值搜索、噪声采样或优化过程。
    """
    honest = _as_update_matrix(honest_deltas, minimum_rows=2)
    attackers = int(num_attackers)
    if attackers < 1:
        raise ValueError("num_attackers 必须 >= 1")
    z = float(z)
    q = float(budget_quantile)
    if not math.isfinite(z) or z < 0.0:
        raise ValueError("stealth_z 必须是有限且 >= 0 的数")
    if not math.isfinite(q) or not 0.0 < q <= 1.0:
        raise ValueError("stealth_budget_quantile 必须在 (0,1] 内")

    mean = honest.mean(dim=0)
    std = honest.std(dim=0, unbiased=False)
    raw = mean + z * std
    budget = honest.norm(p=2, dim=1).quantile(q)
    raw_norm = raw.norm(p=2)
    if float(raw_norm) > float(budget) and float(raw_norm) > EPS:
        raw = raw * (budget / raw_norm)
    elif float(raw_norm) <= EPS:
        raw = torch.zeros_like(raw)
    return raw.unsqueeze(0).expand(attackers, -1).clone()


@torch.no_grad()
def mimic_update(honest_deltas: torch.Tensor, num_attackers: int) -> torch.Tensor:
    """协同复制诚实多数方向：选与其他诚实更新平均余弦最高的客户端并复制。

    例如 8 个客户端中 2 个恶意，只重复复制同一份诚实更新；若它本身通过
    FedTrust 的票数/距离检查，复制品方向完全相同、范数相同，也会被当成
    正常更新。平局时选原始范数更大的诚实客户端（更可能影响聚合均值）。
    """
    honest = _as_update_matrix(honest_deltas, minimum_rows=1)
    attackers = int(num_attackers)
    if attackers < 1:
        raise ValueError("num_attackers 必须 >= 1")
    if honest.shape[0] == 1:
        chosen = honest[0]
    else:
        norms = honest.norm(p=2, dim=1)
        unit = honest / torch.clamp_min(norms[:, None], EPS)
        cosine = unit @ unit.T
        mean_peer_cosine = (cosine.sum(dim=1) - 1.0) / (honest.shape[0] - 1)
        # 同分时偏向范数更大的客户端；最终只复制一个客户端，不拼接多份。
        scores = mean_peer_cosine + 1e-8 * norms
        chosen = honest[int(scores.argmax())]
    return chosen.unsqueeze(0).expand(attackers, -1).clone()


@torch.no_grad()
def update_visibility_metrics(
    uploaded_deltas: torch.Tensor,
    malicious_mask: list[bool] | tuple[bool, ...],
) -> dict[str, float | None]:
    """仅根据本轮最终上传更新计算三类可观测隐蔽性指标（无真实标签参与）。

    返回的指标便于比较“明显翻转/放大”与“影子/模仿”：
      malicious_norm_ratio = mean(||恶意更新||) / median(||诚实更新||)
      malicious_cos_honest_mean = mean_j cos(m_j, mean(H))
      malicious_max_benign_cos = mean_j max_h cos(m_j, h)

    没有恶意或没有诚实更新时返回三个 None，避免把不适用情形误写成 0。
    """
    if not isinstance(uploaded_deltas, torch.Tensor):
        raise TypeError("uploaded_deltas 必须是 torch.Tensor")
    if uploaded_deltas.ndim != 2 or uploaded_deltas.shape[0] != len(malicious_mask):
        raise ValueError("uploaded_deltas 的行数必须与 malicious_mask 一致")
    mask = torch.as_tensor(malicious_mask, dtype=torch.bool)
    if not bool(mask.any()) or bool(mask.all()):
        return {
            "malicious_norm_ratio": None,
            "malicious_cos_honest_mean": None,
            "malicious_max_benign_cos": None,
        }
    work = _as_update_matrix(uploaded_deltas, minimum_rows=2)
    malicious = work[mask]
    honest = work[~mask]
    honest_mean = honest.mean(dim=0)
    honest_mean_unit = honest_mean / torch.clamp_min(honest_mean.norm(p=2), EPS)
    m_norms = malicious.norm(p=2, dim=1)
    cosine_to_mean = (malicious @ honest_mean_unit) / torch.clamp_min(m_norms, EPS)
    benign_unit = honest / torch.clamp_min(honest.norm(p=2, dim=1, keepdim=True), EPS)
    malicious_unit = malicious / torch.clamp_min(m_norms[:, None], EPS)
    cosine_to_benign = malicious_unit @ benign_unit.T
    max_benign_cos = cosine_to_benign.max(dim=1).values
    median_honest_norm = honest.norm(p=2, dim=1).quantile(0.5)
    norm_ratio = m_norms.mean() / torch.clamp_min(median_honest_norm, EPS)
    return {
        "malicious_norm_ratio": float(norm_ratio),
        "malicious_cos_honest_mean": float(cosine_to_mean.mean()),
        "malicious_max_benign_cos": float(max_benign_cos.mean()),
    }
