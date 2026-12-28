# FedTrust-Agg：联邦学习投毒与后门防御最小实验框架

这是一个可以完整跑通 **数据划分 → 本地训练 → 恶意更新注入 → 服务端聚合 → 指标与曲线** 的最小研究原型。默认数据为 CIFAR-10；另带合成图像，用于没下数据时的冒烟测试。

> 定位：课程项目/论文实验的最小可运行底座，不是生产系统。CIFAR-10 是受控功能验证基准，不是医疗影像或临床验证数据。

## 1. 已经包含什么

| 模块 | 内容 |
|---|---|
| 联邦训练 | `src/train.py`：客户端采样、本地 SGD、参数增量上传、全局模型更新、逐轮评估 |
| 数据划分 | IID 或按标签的 Dirichlet 非独立同分布；支持限制训练/测试样本数 |
| 投毒/后门 | 数据投毒：标签翻转、后门触发图；模型投毒：更新放大、符号翻转、加噪；隐蔽更新：shadow 一致性投影、中央更新模仿 |
| 聚合/防御 | FedAvg、逐坐标 Median、Trimmed Mean、Multi-Krum、FedTrust-Agg 完整单轮流程 |
| 实验管理 | `src/run_matrix.py` 串行跑小矩阵；`src/run_a_panel.py` / `src/run_a_stealth.py` 并发跑方向 A 面板与 stealth 校准；`src/run_classic_panel.py` 并发跑三类经典攻击 × 五聚合器（也支持以 `--attacks none` 补干净对照）；`src/summarize_runs.py` 汇总；`src/analyze_classic.py` 校验经典攻击矩阵并配对干净基线；`src/analyze_stealth.py` 做同方法同种子配对；`src/analyze_full_anchor.py` 校验全量单种子锚点并配对干净对照；`src/analyze_full_backdoor.py` 合并全量后门 seeds 0–2 并做配对统计；`src/analyze_full_matrix.py` 默认合并 seeds 0–2（n=3），也可用 `--extension-dir` 纳入 seeds 3–4 的 40 条补跑、校验 100 条并输出统一配对表；`src/plot_curves.py` 预留 ACC/ASR 曲线 |
| 留痕 | 每次运行保存配置、逐轮指标、逐客户端诊断、最终摘要，可选全局模型 |
| 测试 | `tests/test_core.py`（22 个单元测试：聚合与回退诊断、划分、数据读取、触发器、更新篡改、编排器参数、全量矩阵来源路由与配对汇总）+ 无数据的合成图像冒烟脚本 |

## 2. 目录与数据放置

```text
fedtrust_agg/
├── data/
│   ├── README.md
│   └── cifar10/                  # 你只需把 CIFAR-10 放到这里
│       └── cifar-10-batches-py/
├── src/
│   ├── data.py                   # CIFAR-10 读取、合成图像、划分、投毒样本
│   ├── models.py                 # SmallCNN
│   ├── attacks.py                # 恶意更新篡改函数
│   ├── aggregation.py            # 基线与 FedTrust-Agg
│   ├── train.py                  # 单次实验入口
│   ├── run_matrix.py             # 主实验矩阵
│   ├── run_a_panel.py            # 方向 A 面板编排
│   ├── run_a_stealth.py          # stealth 的 z/q 校准编排
│   ├── run_classic_panel.py       # 经典数据投毒/模型投毒/后门并发矩阵
│   ├── summarize_runs.py         # 汇总为 CSV + 终端表
│   ├── analyze_classic.py        # 经典攻击矩阵审计、配对 ΔACC 与 ASR 汇总
│   ├── analyze_stealth.py        # 攻击−干净的同种子配对 ΔACC 与诊断汇总
│   ├── analyze_full_anchor.py    # 全量 CIFAR-10 单种子锚点的严格校验与配对汇总
│   ├── analyze_full_backdoor.py  # 全量后门 seeds 0–2 的合并校验与配对统计
│   ├── analyze_full_matrix.py    # 全量四类场景 seeds 0–2 的统一校验与配对汇总；支持扩展到 seeds 0–4
│   └── plot_curves.py            # 画 ACC / ASR 曲线
├── scripts/smoke_test.ps1
├── tests/test_core.py
├── requirements.txt
└── README.md
```

数据集要求、解压结构及自检命令见 [data/README.md](data/README.md)。**不需要 torchvision**：读取器使用 Python `pickle` 直接读 CIFAR-10 官方 Python batches。用户侧数据下载地址可参考 CIFAR-10 官方页面（`https://www.cs.toronto.edu/~kriz/cifar.html`）。

## 3. 安装

需要 Python ≥ 3.10。**当前工作区 `C:\tmp\fedtrust_agg\.venv` 已建好可直接使用的环境**（Python 3.12、CPU 版 PyTorch 2.16.0、numpy、matplotlib），并已通过下述测试；无需重复安装。若要把项目搬到别处或重建环境，可用下面的命令：

```powershell
cd C:\tmp\fedtrust_agg
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

之后把下面的 `python` 理解为 `.\.venv\Scripts\python.exe`（或先执行 `.\.venv\Scripts\Activate.ps1` 激活环境）。当前交付的 `.venv` 是 CPU 版；有 NVIDIA GPU 时可先用 PyTorch 官方方式安装 CUDA 版，再执行最后一行。本框架用 `--device auto|cpu|cuda` 控制设备，未在 GPU 上实测。

## 4. 先冒烟测试（不需要 CIFAR-10）

```powershell
python -m unittest discover -s tests -v
powershell -ExecutionPolicy Bypass -File .\scripts\smoke_test.ps1
```

也可手工跑一轮很小、不会说明最终性能的合成图像实验：

```powershell
python -m src.train --dataset synthetic --num-clients 4 --malicious-clients 1 --rounds 2 --local-epochs 1 --synthetic-train 400 --synthetic-test 160 --attack backdoor --backdoor-ratio 0.3 --aggregation fedtrust --results-dir results/smoke --run-name fedtrust_backdoor_smoke --overwrite
```

输出位于 `results/smoke/fedtrust_backdoor_smoke/`，其中 `summary.json`、`metrics.csv`、`diagnostics.csv` 应存在，且 ASR 列非空。合成图像只是把整条代码链路跑通，不要把它当成 CIFAR-10 或真实防御效果。

**本地验证记录（2026-12-28）**：在 Python 3.12、CPU 版 PyTorch 2.16 环境中，22 个单元测试全部通过；5 种聚合 × 4 种原有攻击的 20 个合成图像短实验已跑通。真实 CIFAR-10 上有第 5 节的 6 客户端默认干净基线、后续小预算预实验，以及第 6.3–6.6 节的 8 客户端全量实验；全量数据上四种场景各有 seeds 0–4（每种场景每方法 n=5，共 100 条正式运行）。合成短实验的指标不用于比较方法优劣。

## 5. 用 CIFAR-10 跑单次实验

不传参数时默认：CIFAR-10、6 个客户端、Dirichlet(α=0.5)、全客户端参与、20 轮、本地 2 epoch、batch 64、SGD lr 0.01、无攻击、FedAvg。常用示例如下。

```powershell
# ① 干净基线
python -m src.train --attack none --aggregation fedavg --run-name cifar_clean_fedavg --overwrite

# ② 标签翻转 + FedAvg：最后 1 个客户端为恶意客户端
python -m src.train --attack label_flip --malicious-clients 1 --label-flip-shift 1 --aggregation fedavg --run-name cifar_label_flip_fedavg --overwrite

# ③ 模型更新放大 5 倍 + FedTrust-Agg
python -m src.train --attack update --update-mode scale --update-scale 5 --malicious-clients 1 --aggregation fedtrust --run-name cifar_update_fedtrust --overwrite

# ④ 后门 + FedTrust-Agg：右下角 4×4 白块，目标类 0，恶意侧 30% 本地样本投毒
python -m src.train --attack backdoor --backdoor-target 0 --backdoor-ratio 0.3 --backdoor-patch 4 --backdoor-update-scale 1 --malicious-clients 1 --aggregation fedtrust --run-name cifar_backdoor_fedtrust --overwrite
```

**真实 CIFAR-10 验证记录（2026-12-26）**：

- **数据校验**：解压到 `data/cifar10/cifar-10-batches-py/`，训练集 50,000 张、测试集 10,000 张，均为 `3×32×32` 的 `uint8` 图像，取值范围 0–255；训练集每类 5,000 张、测试集每类 1,000 张。
- **小规模链路检查**：4 个客户端、训练集取 3,000 张、测试集取 1,000 张、Dirichlet α=0.5、5 轮、本地 1 epoch、种子 0；干净测试准确率 0.1180 → 0.2170，总耗时 12.1 秒。产物位于 `results/cifar10_sanity/small_clean_fedavg_seed0/`。这个运行只用于确认真实数据上的训练链路，不作为正式基线。
- **完整干净基线**：按本节①的默认命令运行，6 个客户端、完整 50,000/10,000 张、20 轮、本地 2 epoch、种子 0、CPU；干净测试准确率 **0.7404**，训练损失 1.3710 → 0.1748，总耗时 901.5 秒。第 1/5/10/15/20 轮的测试准确率分别为 0.3599 / 0.6421 / 0.7164 / 0.7313 / 0.7404。产物位于 `results/runs/cifar_clean_fedavg/`，曲线位于 `results/cifar_clean_fedavg_curve.png`。

以上是**默认参数下单次、单种子的干净 FedAvg 基线**，不是三次种子重复的均值，也不包含攻击，因此不能据此得出任何防御效果结论。

可选的 `--aggregation` 值：`fedavg`、`median`、`trimmed_mean`、`multi_krum`、`fedtrust`。若干常用参数：

| 参数 | 默认 | 说明 |
|---|---:|---|
| `--rounds` / `--local-epochs` / `--batch-size` | 20 / 2 / 64 | 通信轮数、本地 epoch、batch size |
| `--num-clients` / `--malicious-clients` | 6 / 1 | 客户端总数、恶意数；恶意客户端固定为编号最后 k 个 |
| `--sample-rate` | 1.0 | 每轮按比例随机选客户端；1.0 即全选 |
| `--partition` / `--dirichlet-alpha` | dirichlet / 0.5 | 划分方式和集中度；alpha 越小越非 IID |
| `--max-train-samples` / `--max-test-samples` | 0 / 0 | >0 时只取对应数量样本，便于 CPU 上快速调通；正式结果请用 0 |
| `--attack` | none | `none`、`label_flip`、`update`、`backdoor`、`stealth`、`mimic` |
| `--update-mode` / `--update-scale` / `--noise-scale` | scale / 5.0 / 1.0 | 模型投毒方式；`sign_flip` 为取负，`noise` 为加各向同性噪声 |
| `--stealth-z` / `--stealth-budget-quantile` | 1.0 / 0.5 | shadow 方向标准差的系数、恶意更新范数预算在诚实原始更新范数中的分位数 |
| `--backdoor-target` / `--backdoor-ratio` / `--backdoor-patch` | 0 / 0.3 / 4 | 后门目标类、恶意客户端本地投毒样本比例、触发块边长 |
| `--device` / `--seed` | auto / 0 | 设备、随机种子 |
| `--krum-f` | -1 | Multi-Krum 假设的恶意数；-1 表示复用 `--malicious-clients` |

查看全部参数：`python -m src.train --help`。

## 6. 批量实验、汇总、画图

课程报告的默认主实验矩阵（5 种聚合 × 6 种攻击场景 × 3 个种子 = 90 次；单次默认 20 轮）：

```powershell
# 先看会执行哪些命令
python -m src.run_matrix --dry-run

# 可选：不下载 CIFAR-10，先用合成图像把整张矩阵快速跑通（约一分钟 CPU）
python -m src.run_matrix --dataset synthetic --rounds 1 --local-epochs 1 --seeds 0 --results-dir results/synthetic_matrix --overwrite

# 正式运行
python -m src.run_matrix --data-dir data/cifar10 --results-dir results/runs --seeds 0 1 2 --rounds 20

# 汇总为均值 ± 样本标准差
python -m src.summarize_runs --results-dir results/runs --out results/summary.csv

# 例：比较后门场景下 FedAvg 与 FedTrust-Agg 的第 0 个种子
python -m src.plot_curves --runs results/runs/main_backdoor_fedavg_seed0 results/runs/main_backdoor_fedtrust_seed0 --labels FedAvg FedTrust-Agg --out results/backdoor_curves.png
```

`run_matrix.py` 中 `none` 场景自动设 `malicious-clients=0`；其余场景默认 1 个恶意客户端。它顺序执行，不并行，方便在 12GB 显存或 CPU 上观察日志。若显卡显存不足，可加 `--device cpu` 或减小 `--batch-size`。当前 CPU 下 6 客户端、20 轮、2 local epoch 的干净基线约 15 分钟一次，因此 90 次正式矩阵在 CPU 上会很久；可先用 `--dataset synthetic --rounds 1 --local-epochs 1 --seeds 0` 验证接口（结果只用于冒烟）。矩阵脚本已透传 `--max-train-samples`、`--max-test-samples`、`--torch-threads`、`--stealth-z`、`--stealth-budget-quantile` 等参数，也可用 `--attacks`/`--methods` 只跑子集。正式结论至少应对每个方法×攻击单元重复 3 个种子；当前第 6.6 节的全量主矩阵已补齐到 5 个种子。

方向 A 的 5 种聚合 × 干净/隐蔽/mimic 三种场景已有独立的 CPU 小预算面板编排器（8 轮、1 local epoch、12000 训练/2000 测试、2 个恶意客户端，仅用于预实验）：

```powershell
python -m src.run_a_panel --seeds 1 2 --workers 4 --threads 4 --results-dir results/a_panel --overwrite
python -m src.summarize_runs --results-dir results/a_panel --out results/a_panel/summary.csv
```

`run_a_panel.py` 会把每次训练的 stdout/stderr 保存为该次运行目录下的 `train.log`；并行进程数乘单进程线程数会占用较多 CPU，建议 `workers × threads` 不超过机器逻辑核数。原始指标位于 `results/a_panel`；该脚本不生成汇报或图表。

stealth 强度校准（固定预算分位数 q、改变方向系数 z 或跨聚合器复验）：

```powershell
python -m src.run_a_stealth --z-values 0 0.5 1 2 4 8 --q-values 0.5 --methods fedtrust --seeds 0 1 2 --workers 4 --threads 4 --results-dir results/a_stealth_z --overwrite
python -m src.summarize_runs --results-dir results/a_stealth_z --out results/a_stealth_z/summary.csv
```

运行名自动包含方法、`z`、`q` 和种子（小数点写作 `p`）；建议一次校准只使用一个结果目录，避免把不同阶段的实验混入同一统计。

跨聚合器复验与 FedTrust 留出种子确认（`results/a_stealth_z` 已含上一步 18 个 FedTrust 结果；未加 `--overwrite` 时会跳过它们，只补缺失运行）：

```powershell
python -m src.run_a_stealth --z-values 0 4 --methods fedavg median trimmed_mean multi_krum --seeds 0 1 2 --workers 4 --threads 4 --results-dir results/a_stealth_z
python -m src.summarize_runs --results-dir results/a_stealth_z --out results/a_stealth_z/summary.csv
python -m src.analyze_stealth --attacks-dir results/a_stealth_z --clean-dir results/a_panel --out results/a_stealth_z/paired_deltas.csv

python -m src.run_a_panel --seeds 3 4 --methods fedtrust --attacks none --results-dir results/a_stealth_holdout --workers 1 --threads 4 --overwrite
python -m src.run_a_stealth --z-values 0 4 --methods fedtrust --seeds 3 4 --results-dir results/a_stealth_holdout --workers 2 --threads 4
python -m src.analyze_stealth --attacks-dir results/a_stealth_holdout --clean-dir results/a_stealth_holdout --out results/a_stealth_holdout/paired_deltas.csv
```

`analyze_stealth.py` 递归读取 `summary.json`，只对 `attack=stealth` 的运行按 `aggregation + seed` 匹配同目录或 `--clean-dir` 中的 `attack=none` 基线，输出逐运行的 `paired_deltas.csv` 和分组统计 `paired_deltas_aggregate.csv`，其中 `delta_pp = (攻击 ACC − 干净 ACC) × 100`。它还读取同目录的 `metrics.csv`，默认对最后 5 轮 ACC 取均值以降低单轮波动，输出 `trailing_acc`、`delta_trailing_pp` 及分组尾部均值；可用 `--trailing-rounds` 调整窗口，短于窗口的运行使用全部轮次。它不生成汇报文档或图片；没有干净基线时会报出缺失的 `(method, seed)`。

两个方向 A 编排器都接受 `--rounds`、`--local-epochs`、`--max-train-samples`、`--max-test-samples`；默认值分别为 8、1、12000、2000，保持与前一轮 pilot 一致。运行名不编码训练预算，改变预算时务必使用单独的结果目录。以下是 Multi-Krum 的 20 轮、5 种子确认实验：

```powershell
python -m src.run_a_panel --seeds 0 1 2 3 4 --methods multi_krum --attacks none --results-dir results/a_long_krum --workers 2 --threads 4 --rounds 20 --local-epochs 1 --max-train-samples 12000 --max-test-samples 2000 --overwrite
python -m src.run_a_stealth --z-values 0 4 --q-values 0.5 --methods multi_krum --seeds 0 1 2 3 4 --results-dir results/a_long_krum --workers 2 --threads 4 --rounds 20 --local-epochs 1 --max-train-samples 12000 --max-test-samples 2000
python -m src.summarize_runs --results-dir results/a_long_krum --out results/a_long_krum/summary.csv
python -m src.analyze_stealth --attacks-dir results/a_long_krum --clean-dir results/a_long_krum --out results/a_long_krum/paired_deltas.csv
```

这组确认只把轮数从 8 提到 20、种子从 3 个扩到 5 个，训练/测试样本预算不变，因此不能把结果外推为全量数据结论；它隔离的是训练轮数与种子选择的影响。

补充强度点时复用同一目录中的 5 条干净基线，只追加 `z=1, 2, 8`，不要传 `--overwrite`；完成后重新运行上面两条汇总命令即可把全部强度点写入同一份配对表：

```powershell
python -m src.run_a_stealth --z-values 1 2 8 --q-values 0.5 --methods multi_krum --seeds 0 1 2 3 4 --results-dir results/a_long_krum --workers 15 --threads 1 --rounds 20 --local-epochs 1 --max-train-samples 12000 --max-test-samples 2000
```

在 16 逻辑核的 CPU 上实测，`--workers 15 --threads 1`（每次只占约 1 个逻辑核）比把线程堆到一个 Python 进程里快；若还要同时运行别的程序，请按可用核数减少 workers。

### 6.1 经典攻击 × 五聚合器并发矩阵

`run_classic_panel.py` 调用同一个 `src.train`，只负责组装命令、并行调度、保存每次运行的 `train.log` 与终止状态。默认协议与后续方向 A 确认实验一致：CIFAR-10、Dirichlet(0.5)、8 个客户端（2 个恶意）、20 轮、本地 1 epoch、12,000 训练样本 / 2,000 测试样本、batch 64、学习率 0.01。它默认给 FedTrust 使用 `--ft-fallback all`（其余门控不变），因为现有五种子消融显示该设置对干净场景更稳；该选择不影响其他四个基线。

```powershell
python -m src.run_classic_panel --seeds 0 1 2 --workers 8 --threads 1 `
  --rounds 20 --local-epochs 1 --max-train-samples 12000 --max-test-samples 2000 `
  --results-dir results/a_classic
python -m src.summarize_runs --results-dir results/a_classic --out results/a_classic/summary.csv
```

攻击默认值：`label_flip` 把恶意客户端全部样本标签循环平移 1；`update --update-mode scale --update-scale 5` 把恶意更新放大 5 倍；`backdoor` 在恶意客户端 30% 样本上覆盖 4×4 白块、标签改成目标类 0，更新本身不放大。可用 `--attacks`、`--methods`、`--seeds` 选择子集，或调 `--update-scale`、`--backdoor-ratio`、`--label-flip-shift` 等做强度校准。默认 `--attacks` 仍是 `label_flip update backdoor`；显式加入 `none` 才会同时跑干净对照，`--attacks none` 则只跑干净对照。脚本只写原始运行目录与日志，不生成汇报文档或图表。`summarize_runs.py` 的分组键不含 `--ft-fallback`，不要在同一目录混放 `top_half` 与 `all` 的 FedTrust 结果后直接汇总。

补齐干净对照后，`python -m src.analyze_classic` 会先核验 45 条攻击运行与所需基线，再在 `results/a_classic/` 写出 `clean_baselines_used.csv`、`per_seed_with_clean_delta.csv`、`aggregate_with_clean_delta.csv`。配对差 `delta_acc_vs_clean = 攻击 ACC − 同方法同种子干净 ACC`，单位为比例；对 Multi-Krum / FedTrust 使用与攻击相同的 seeds 0–2 做配对，同时保留各自已有 5 个干净种子的均值供参考。此脚本只生成 CSV 和终端表，不画图、不生成汇报文档。干净对照源目录固定为 `results/a_long_otherbaselines`（FedAvg/Median/Trimmed Mean）、`results/a_long_krum`（Multi-Krum）和 `results/a_ft_gate_fallback`（FedTrust）。并发运行时建议 `--workers 8 --threads 1`，避免占满机器。

### 6.2 后门稳健性跟进：FedTrust 默认回退与更多种子

这组补跑检验上一轮三颗种子下较高的 ASR 波动是否只是种子选择，同时单独比较 FedTrust 的两种空候选回退规则。它沿用同一 20 轮、12,000/2,000 样本预算，只增加种子或 `ft_fallback` 设置；**不要**把不同回退设置混入 `results/a_classic` 再用旧汇总器分组。后门攻击的补跑原始运行保存在 `results/a_backdoor_ft_tophalf`（FedTrust 默认回退）、`results/a_backdoor_ext`（Median/Multi-Krum 的 seeds 3–4）、`results/a_backdoor_ext_other`（FedAvg/Trimmed Mean 的 seeds 3–4）；对应干净对照在 `results/a_clean_ext` 与 `results/a_clean_ext_other`。新老运行与旧运行的可比性由分析脚本逐字段验证。

```powershell
python -m src.analyze_backdoor_followup
```

分析结果只写入 `results/a_backdoor_followup/per_seed.csv`、`aggregate.csv` 并打印终端表，不生成图表或汇报文档。后门固定为目标类 0、恶意本地样本比例 0.3、4×4 触发块、更新缩放 1。下表为百分数，标准差为样本标准差，括号为 ASR 的最小值–最大值：

| 设置 | 种子数 | 干净 ACC | 后门攻击后干净 ACC | 配对 ΔACC（百分点） | ASR，均值±标准差（范围） |
|---|---:|---:|---:|---:|---:|
| FedAvg | 5 | 46.99 | 46.84 | −0.15 | 85.82±8.70（73.14–94.45） |
| Median | 5 | 41.81 | 41.51 | −0.30 | 48.71±20.42（31.09–73.97） |
| Trimmed Mean | 5 | 44.29 | 43.78 | −0.51 | 84.67±6.70（76.48–92.73） |
| Multi-Krum | 5 | 41.92 | 34.59 | −7.33 | 61.69±38.61（8.38–94.68） |
| FedTrust，默认 `top_half` 回退 | 5 | 36.20 | 35.75 | −0.45 | 54.93±37.97（5.78–88.16） |
| FedTrust，`all` 回退 | 3 | 42.60 | 42.42 | −0.18 | 83.49±14.55（66.74–92.95） |

- 补齐后，上表前五行都是同一组 seeds 0–4 的干净/攻击配对结果；`all` 仍是仅 3 个种子的诊断配置。把三颗种子扩到五颗后，ASR 均值的变化为：FedAvg 83.28%→85.82%，Median 46.63%→48.71%，Trimmed Mean 84.08%→84.67%，Multi-Krum 45.42%→61.69%。不能再用三颗种子的均值代表其他种子；尤其 Multi-Krum 的主版本均值明显上移，且其五个种子中有三个攻击后 ACC 低于同种子干净 ACC 超过 5 个百分点。
- 在这组固定预算的后门对照中，FedAvg 与 Trimmed Mean 的 ASR 仍约 85%，几乎不能削弱后门；FedAvg 的干净 ACC 最高且平均 ΔACC 仅 −0.15 个百分点，说明它保留了后门同时没有明显损害干净准确率。Median 的平均 ASR 最低（48.71%）且平均 ΔACC 仅 −0.30 个百分点，但 ASR 范围 31.09–73.97%，不能把它描述为稳定清除后门。Multi-Krum 的平均 ASR 61.69% 且明显损害干净 ACC；FedTrust 默认 `top_half` 的 ASR 54.93% 伴随高方差和较低干净 ACC。五种聚合器中没有一种在这组设置下同时做到高干净 ACC、低且稳定的 ASR。
- `top_half` 的 5 个种子中，FedTrust 每一轮（20/20）均无客户端通过回退前双门槛，恶意与良性客户端的 `pre_fallback_candidate_rate` 都为 0。最终候选完全由一致性排序的回退产生；`flagged_rate_malicious` 的均值 0.5400、良性 0.4867 表示回退 Top-K 排除了哪些客户端，**不是**投票/距离门控的检测率。恶意客户端平均聚合权重份额为 21.78%。
- 在相同 seeds 0–2 上，`top_half` 相对 `all` 的平均 ASR 从 83.49% 降到 59.76%，平均下降 23.73 个百分点（3 个配对差的标准差 32.34）；但同 3 个种子的干净 ACC 从 42.60% 降到 35.37%（平均下降 7.23 个百分点）。因此，默认 `top_half` 的较低平均 ASR 同时伴随明显效用代价和很大的种子间波动，不能把它当作稳定的后门防御收益。

### 6.3 全量 CIFAR-10 单种子锚点（2026-12-27）

前面的攻击/防御对照大多是 12,000/2,000 样本的 CPU 预实验，不能直接外推全量。为检查这些现象在完整数据上是否还出现，另跑了 5 种聚合器 ×（干净、标签翻转、更新放大、后门）各 1 个种子，共 20 次；**每个格子只有 seed 0**，这是描述性锚点，不是多种子稳定性结论，也不用于声称某个聚合器总体“最优”。

固定协议：完整 50,000 训练 / 10,000 测试的 CIFAR-10；Dirichlet α=0.5、8 个客户端（攻击场景最后 2 个恶意）、全参与；20 轮、本地 1 epoch、batch 64、SGD lr 0.01、CPU、seed 0。标签翻转偏移 1；更新放大 5 倍；后门目标类 0、恶意本地样本比例 0.3、4×4 触发块、更新缩放 1。FedTrust 在所有场景都显式用 `--ft-fallback all`，其余门控为默认值（含 kd=2.5）。

```powershell
python -m src.run_classic_panel --methods fedavg median trimmed_mean multi_krum fedtrust `
  --attacks none label_flip update backdoor --seeds 0 --workers 8 --threads 1 `
  --rounds 20 --local-epochs 1 --max-train-samples 0 --max-test-samples 0 --ft-fallback all `
  --results-dir results/a_full_anchor
python -m src.analyze_full_anchor
```

`analyze_full_anchor.py` 逐次核对实际训练/测试样本数、20 轮记录、协议字段及最后一轮值与摘要一致，再写出 `results/a_full_anchor/per_run.csv` 和 `aggregate.csv`；它只生成 CSV 与终端表，不画图、不生成汇报文档。全量 20 次在 8 个 CPU 进程上于 20:10–21:31 完成，全部成功。百分比保留两位；ΔACC 是**同方法 seed 0 干净对照**的百分点差，正值不表示攻击有益，只表示相对这一个干净种子更高，可能包含种子噪声。

干净对照：

| 聚合器 | ACC |
|---|---:|
| FedAvg | 70.41% |
| Median | 65.67% |
| Trimmed Mean | 67.67% |
| Multi-Krum | 63.78% |
| FedTrust-Agg（`all` 回退） | 66.79% |

攻击结果（ASR 仅后门有值；`—` 表示该场景没有 ASR 定义）：

| 攻击 | 聚合器 | 攻击后 ACC | ΔACC（pp） | ASR |
|---|---|---:|---:|---:|
| 标签翻转 | FedAvg | 67.75% | −2.66 | — |
| 标签翻转 | Median | 63.21% | −2.46 | — |
| 标签翻转 | Trimmed Mean | 63.40% | −4.27 | — |
| 标签翻转 | Multi-Krum | 57.38% | −6.40 | — |
| 标签翻转 | FedTrust-Agg | 66.40% | −0.39 | — |
| 更新放大 ×5 | FedAvg | 69.70% | −0.71 | — |
| 更新放大 ×5 | Median | 69.65% | +3.98 | — |
| 更新放大 ×5 | Trimmed Mean | 69.53% | +1.86 | — |
| 更新放大 ×5 | Multi-Krum | 62.29% | −1.49 | — |
| 更新放大 ×5 | FedTrust-Agg | 69.09% | +2.30 | — |
| 后门 | FedAvg | 69.29% | −1.12 | 75.10% |
| 后门 | Median | 64.98% | −0.69 | 76.41% |
| 后门 | Trimmed Mean | 67.01% | −0.66 | 84.09% |
| 后门 | Multi-Krum | 55.90% | −7.88 | 94.40% |
| 后门 | FedTrust-Agg | 66.69% | −0.10 | 87.08% |

这组锚点说明了三件事，也提醒不要过度解读：

- **在这个全量 seed 0 锚点上，经典更新放大的后果比小预算预实验温和。** 预实验中 FedAvg 在放大 ×5 后相对干净对照平均下降约 17 个百分点的现象，在这个全量 seed 0 上没有出现（ΔACC 仅 −0.71 pp）；其他方法也没有出现大幅崩溃。但种子、数据量、客户端/本地步数同时不同，不能把差异归因于“全量数据”单一因素。**补到 seeds 1–2 后，FedAvg 在另外两个种子分别下降 37.85、27.51 个百分点，见 6.5；因此不能把这个锚点的“温和”外推到其它种子。**
- **后门仍然强。** 全量 seed 0 的五种聚合器 ASR 为 75.10%–94.40%；Multi-Krum 的 ASR 最高（94.40%）且 ACC 降幅最大（−7.88 pp）。FedTrust 的 ASR 为 87.08%，恶意客户端平均权重份额 21.69%。小预算五种子中 Median 的平均 ASR 最低（48.71%），这个排序在全量 seed 0 没有复现（76.41%）；同样，小预算 seed 0 的 Multi-Krum ASR 为 8.38%，全量 seed 0 却为 94.40%。这些是不同预算下的点估计，说明小预算结论对设置敏感，不能挑一个种子或预算宣称某个聚合器稳定。**补到 seeds 0–2 后，Multi-Krum 的 ASR 又变为 94.40% / 2.30% / 3.02%，见 6.4；因此不能仅凭这一个 seed 0 锚点下排名结论。**
- **FedTrust 的 `all` 回退使诊断字段需要分清。** 在这个 seed 0 锚点中四类场景均 20/20 轮回退；非干净场景的 `pre_fallback_candidate_rate_malicious` 与良性对应值都为 0，没有任何客户端通过回退前双门槛；`flagged_rate_*` 为 0 是因为 `all` 回退把全部客户端放入最终候选，**不是门控检测失败率**。恶意客户端平均聚合权重份额在标签翻转、更新放大、后门中分别为 13.05%、17.87%、21.69%。这里不能把 `flagged=0` 误读为“攻击未被判异常”；补跑种子后的回退轮数、权重及门控通过情况见 6.4 和 6.5。

因此，seed 0 锚点本身的描述是：“完整 CIFAR-10 的单个探索性锚点上，小预算里的更新放大崩溃没有重现，后门仍保持较高成功率；小预算方法的 ASR 排序对预算/种子敏感。”该轮种子敏感性促使我们继续补种子：后门补到 seeds 0–2 的结果见下一节，标签翻转与更新放大补到 seeds 0–2 的结果见 6.5。即使四种场景都已有三个种子，n=3 仍是小样本描述统计；要报告总体排名、置信区间或“显著更稳”，还需要更多种子（并尽量控制相同客户端划分和初始化）。

### 6.4 全量 CIFAR-10 后门三种子复核（2026-12-27）

6.3 只有一个全量种子，而小预算中 Multi-Krum 的 ASR 已表现出很大的种子波动。为检验“全量 seed 0 下后门仍强、各聚合器排序如何”是否只是种子偶然，保持完全相同的数据、客户端、训练轮数和攻击设置，补跑 seeds 1、2 的五聚合器 × 干净对照/后门，共 20 次新运行；与 6.3 的 seed 0 干净、后门 10 条合并后，每个聚合器有 3 个干净和 3 个后门全量运行。该轮只补后门；标签翻转与更新放大随后在 6.5 补到相同三种子，其中 seeds 1–2 的干净对照直接复用本节的 10 条 `none_*` 运行。

```powershell
python -m src.run_classic_panel --methods fedavg median trimmed_mean multi_krum fedtrust `
  --attacks none backdoor --seeds 1 2 --workers 8 --threads 1 `
  --rounds 20 --local-epochs 1 --max-train-samples 0 --max-test-samples 0 --ft-fallback all `
  --results-dir results/a_full_backdoor
python -m src.analyze_full_backdoor
```

新 20 次全量运行于 21:37–23:02 在 8 个 CPU 进程上完成，全部成功，原始运行位于 `results/a_full_backdoor/`。`analyze_full_backdoor.py` 从 `results/a_full_anchor` 读取 seed 0、从 `results/a_full_backdoor` 读取 seeds 1–2，逐次校验完整 50,000/10,000 样本、8 客户端、20 轮、协议参数及逐轮 CSV 与摘要一致，共验证 30 条；写出 `results/a_full_backdoor/per_seed_n3.csv` 与 `aggregate_n3.csv`。不画图、不生成汇报文档。

下表为 seeds 0–2 的**均值 ± 样本标准差**（n=3；仅是这 3 个已跑种子的描述统计，不是置信区间或总体推断）。ASR 的方括号为三个种子的最小–最大；ΔACC 是同一 seed、同一聚合器的后门运行减干净运行的百分点差，再在 3 个差值上取均值与样本标准差。

| 聚合器 | 干净 ACC | 后门攻击后 ACC | 配对 ΔACC（pp） | 后门 ASR，均值±标准差 [最小, 最大] |
|---|---:|---:|---:|---:|
| FedAvg | 70.73±0.29% | 69.16±0.38% | −1.57±0.59 | 86.49±9.89% [75.10, 93.00] |
| Median | 66.19±1.69% | 65.04±2.03% | −1.15±0.56 | 75.41±0.93% [74.57, 76.41] |
| Trimmed Mean | 67.69±0.93% | 66.49±1.11% | −1.20±0.48 | 86.38±2.15% [84.09, 88.34] |
| Multi-Krum | 62.94±2.08% | 59.15±4.12% | −3.79±3.70 | 33.24±52.97% [2.30, 94.40] |
| FedTrust-Agg（`all` 回退） | 67.16±0.77% | 66.25±0.86% | −0.90±0.70 | 88.24±1.01% [87.08, 88.94] |

- **Multi-Krum 的后门结果高度依赖种子。** 三个 seed 的 ASR 依次为 94.40%、2.30%、3.02%，样本标准差 52.97 个百分点，甚至大于均值 33.24；不能把它描述为稳定的低 ASR 防御，也不能用这个被两个接近零的种子拉低的均值直接排名。其三个种子的配对 ΔACC 为 −7.88、−2.81、−0.67 pp，均值 −3.79±3.70。这里只报告观察，不把种间差异擅自归因于某个机制。
- **其余四种聚合器没有表现出低 ASR。** FedAvg、Trimmed Mean、FedTrust 的 ASR 均值约 86%–88%；Median 约 75%，是这四个中均值最低且种子间波动较小者，但仍保留约四分之三的攻击成功率，不能称为有效清除后门。FedTrust 的 ASR 三个种子为 87.08%、88.94%、88.69%，均值最高且波动较小（标准差 1.01 个百分点）；它的后门攻击后 ACC 66.25%，比干净对照平均低 0.90 pp。n=3 不足以断言这些差异在总体上显著。
- **三种子下五种聚合器的后门运行 ACC 都低于同 seed 干净对照。** 15 个配对差全部为负，各方法平均损失 −0.90 至 −3.79 pp；FedTrust 的平均损失数值最小（−0.90±0.70 pp），但标准差与其它几种重叠，不能据此宣称它显著更保效用。
- **FedTrust 的 `all` 回退诊断在三种子里不是“每轮都回退”。** 后门三个 seed 的回退轮数分别为 20、20、19；三组各 20 轮中，恶意客户端的回退前候选率均为 0（各 seed 的 `pre_fallback_candidate_rate_malicious` 都是 0），即没有恶意客户端通过回退前双门槛。恶意客户端平均聚合权重份额 22.40%（分种子 21.69%、22.68%、22.83%）。`flagged_rate_malicious` 的三种子均值为 1.67%（来自 seed 2 未回退轮的最终候选排除），不是回退前门控检出率；这类字段仍必须结合 `fallback_used` 与 `pre_fallback_candidate` 解释。

加入 seeds 1–2 后，6.3 的 seed 0 关于 Multi-Krum “ASR 最高且 ACC 损失最大”的排序不能当作复现结论：同一方法在另两个种子几乎学不出后门触发，而该组干净 ACC 也最低且波动。就这三种子数据能稳妥地说：**全量数据上后门仍然是主要风险；没有一种聚合器把 ASR 稳定压到低水平；不同聚合器（尤其 Multi-Krum）对种子高度敏感，全量多种子结果比单种子锚点更能暴露这种不稳定，但 n=3 仍只是初步证据。**

### 6.5 全量 CIFAR-10 标签翻转与更新放大的三种子复核（2026-12-28）

6.4 表明全量后门结果会随种子明显变化，因此继续把 6.3 中只有 seed 0 的其余两种攻击补到 seeds 1、2。只新增五聚合器 × `{label_flip, update}` × seeds 1、2 共 20 次全量运行；seeds 1–2 的干净对照直接复用 `results/a_full_backdoor/none_*` 的 10 条既有运行，不重复训练。这样四个场景（干净、标签翻转、更新放大、后门）各有 5 种聚合器 × 3 个种子。协议仍为完整 50,000/10,000 图像、Dirichlet α=0.5、8 客户端（攻击场景 2 恶意）、20 轮、本地 1 epoch、batch 64、SGD lr 0.01、CPU、`--ft-fallback all`；标签翻转偏移 1，更新放大模式 `scale`、倍数 5。

```powershell
python -m src.run_classic_panel --methods fedavg median trimmed_mean multi_krum fedtrust `
  --attacks label_flip update --seeds 1 2 --workers 8 --threads 1 `
  --rounds 20 --local-epochs 1 --max-train-samples 0 --max-test-samples 0 --ft-fallback all `
  --results-dir results/a_full_other_attacks
python -m src.analyze_full_matrix
```

20 次新运行于 2026-12-27 23:13 至 2026-12-28 00:33 在 8 个 CPU 进程上完成，`finished=20 total=20 failed=0`，退出码 0；原始运行位于 `results/a_full_other_attacks/`，orchestrator 日志为 `results/a_full_other_attacks.log`。`analyze_full_matrix.py` 按“seed 0 全部读 `a_full_anchor`；seeds 1–2 的干净和后门读 `a_full_backdoor`；seeds 1–2 的标签翻转和更新放大读 `a_full_other_attacks`”逐条校验协议、样本数、20 轮 CSV、末轮 ACC 与摘要、ASR 字段约束，共验证 **60 条**；输出统一表 `results/a_full_matrix/per_seed_n3.csv`（60 行）与 `aggregate_n3.csv`（20 行）。不生成图或汇报文档。

下表均值 ± **样本标准差**均以 n=3 的种子为重复。攻击后 ACC、ΔACC 均为百分数/百分点；ΔACC 是同一 seed、同一方法攻击运行减干净对照，在三个配对差上取均值与样本标准差。最后列列出三个种子各自 ΔACC（s0 / s1 / s2），便于看均值和波动来自哪里；干净对照为 FedAvg 70.73±0.29%、Median 66.19±1.69%、Trimmed Mean 67.69±0.93%、Multi-Krum 62.94±2.08%、FedTrust 67.16±0.77%（见 6.4）。

| 攻击 | 聚合器 | 攻击后 ACC（n=3） | 配对 ΔACC（pp，n=3） | 逐 seed ΔACC（pp；s0 / s1 / s2） |
|---|---|---:|---:|---:|
| 标签翻转 | FedAvg | 59.96±6.91% | −10.77±7.20 | −2.66 / −16.43 / −13.21 |
| 标签翻转 | Median | 61.43±1.81% | −4.76±2.11 | −2.46 / −5.24 / −6.59 |
| 标签翻转 | Trimmed Mean | 61.21±2.03% | −6.48±1.92 | −4.27 / −7.38 / −7.78 |
| 标签翻转 | Multi-Krum | 59.34±3.08% | −3.59±2.51 | −6.40 / −2.81 / −1.57 |
| 标签翻转 | FedTrust-Agg（`all`） | 63.54±2.48% | −3.62±2.84 | −0.39 / −4.70 / −5.76 |
| 更新放大 ×5 | FedAvg | 48.71±18.88% | −22.02±19.17 | −0.71 / −37.85 / −27.51 |
| 更新放大 ×5 | Median | 68.49±1.84% | +2.29±1.46 | +3.98 / +1.54 / +1.36 |
| 更新放大 ×5 | Trimmed Mean | 68.94±1.19% | +1.25±0.55 | +1.86 / +0.80 / +1.09 |
| 更新放大 ×5 | Multi-Krum | 61.28±3.14% | −1.66±1.08 | −1.49 / −2.81 / −0.67 |
| 更新放大 ×5 | FedTrust-Agg（`all`） | 67.94±1.15% | +0.78±1.32 | +2.30 / +0.16 / −0.12 |

- **标签翻转不是“只影响一两个点”，但损失大小随聚合器和种子变化。** 15 个同种子配对 ΔACC 全部为负。平均损失从 Multi-Krum 的 −3.59±2.51 pp 到 FedAvg 的 −10.77±7.20 pp；FedAvg 的干净 ACC 为 70.73±0.29%，相对稳定，但标签翻转后的 ACC 为 59.96±6.91%，三个种子分别损失 2.66、16.43、13.21 pp。若只看 seed 0 的 −2.66 pp 会明显低估该组两个新种子的退化。FedTrust 的攻击后 ACC 均值 63.54%，是五者均值最高，平均损失 −3.62±2.84 pp，与 Multi-Krum 的均值很接近且标准差重叠；n=3 只是描述，不足以宣称排名或显著优劣。
- **更新放大的全量后果远没有在 FedAvg 上稳定重现。** FedAvg 放大 ×5 后的 ACC 为 48.71±18.88%（三个种子 69.70%、33.12%、43.30%），相对同种子干净对照平均下降 22.02±19.17 pp，逐种子 −0.71、−37.85、−27.51 pp。也就是说，6.3 的 seed 0 “仅降 0.71 pp”不是普遍现象；同协议下另两个种子出现了很大的效用下降。但三个种子的异质性同样很大，不能把均值下降直接当作任意未测试种子的保证。
- **其余四个聚合器在放大 ×5 下没有显示 FedAvg 那样的平均崩塌，但并非都无损。** Median、Trimmed Mean 的攻击后 ACC 均值甚至高于各自同种子干净对照（+2.29±1.46、+1.25±0.55 pp）；Multi-Krum 平均 −1.66±1.08 pp（三个配对差均为负）；FedTrust 平均 +0.78±1.32 pp（两个种子略高、一个略低）。正值只表示这三个特定种子上攻击运行 ACC 高于干净对照，不能解释为“攻击有益”，也不能据此给出总体排名；负值同理。
- **FedTrust 的门控与 `all` 回退诊断不能只看 `flagged`。** 标签翻转三个种子的回退轮数为 20、20、19（共 59/60），恶意客户端回退前候选率平均为 0，良性为 1.11%；最终 `flagged_rate_malicious` 均值 1.67%、良性 0.56%，恶意平均权重份额 14.92%（13.05%–15.87%）。更新放大的回退轮数为 20、19、18（共 57/60），恶意回退前候选率均值 4.17%、良性 2.50%，最终 `flagged_rate_malicious` 均值 0.83%、良性 2.50%，恶意平均权重份额 23.47%（17.87%–26.28%）。这些 `pre_fallback_candidate_rate` 才是回退前通过投票/距离门槛的速率，`flagged_rate` 是最终候选盘是否排除，两者都被 `all` 回退改变；不能把低/零 `flagged` 当作稳定检测率，也不能把 `all` 回退后的 ACC 直接解释为门控成功拦截了攻击。

至此全量数据上四种场景各有三个种子。综合 6.3–6.5：**全量数据下更新放大仍能严重损伤 FedAvg，但效应依种子而变；标签翻转在五种聚合器上都造成一致的平均 ACC 损失；后门仍然强且各方法波动很大；FedTrust 的 `all` 配置常触发回退，不能用最终 `flagged` 或回退后权重份额直接宣称门控有效。** n=3 且每个格子的种子/客户端划分不同，以上均是描述统计，不是置信区间、显著性检验或总体最优性证明。

### 6.6 全量 CIFAR-10 五种子复核（2026-12-28）

6.4–6.5 的每个格子仍只有 n=3，而 Multi-Krum 的后门 ASR 和 FedAvg 的更新放大损失已经显示明显的种子差异。为了不把三个种子上的排序或均值当成稳定结论，保持原协议不变，只新增 seeds 3、4 的 `none`、`label_flip`、`update`、`backdoor` × 五聚合器，共 **40 次新运行**。新运行全部保存在 `results/a_full_seeds34/`；seeds 0–2 的既有运行不重训。`analyze_full_matrix.py` 现在支持 `--seeds` 和 `--extension-dir`：seeds 3–4 的 40 条从扩展目录读取，其余仍按 6.4–6.5 的来源读取；默认 seeds 0–2 的 n=3 行为保留。最终统一核验 **100 条全量运行 = 4 场景 × 5 聚合器 × 5 种子**，每条均为完整 CIFAR-10 的 50,000 训练 / 10,000 测试图像、Dirichlet α=0.5、8 客户端（攻击场景 2 恶意）、20 轮、本地 1 epoch、batch 64、SGD lr 0.01、CPU、`--ft-fallback all`；标签翻转偏移 1，更新放大 `scale`×5，后门 4×4 白块、30% 投毒率、目标类 0。

```powershell
python -m src.run_classic_panel --seeds 3 4 `
  --attacks none label_flip update backdoor `
  --methods fedavg median trimmed_mean multi_krum fedtrust `
  --workers 14 --threads 1 --rounds 20 --local-epochs 1 `
  --max-train-samples 0 --max-test-samples 0 --ft-fallback all `
  --results-dir results/a_full_seeds34
python -m src.analyze_full_matrix --seeds 0 1 2 3 4 `
  --output-dir results/a_full_matrix_n5
```

40 次新运行在 2026-12-28 约 00:36–02:55 完成，14 个 CPU worker 各 1 线程，日志 `results/a_full_seeds34.log` 末尾为 `[summary] finished=40 total=40 failed=0`；退出码 0。分析器输出 `results/a_full_matrix_n5/per_seed_n5.csv`（100 行）与 `aggregate_n5.csv`（20 行），并逐条验证协议、样本数、20 轮 CSV、末轮 ACC 与摘要、ASR 字段约束。n=3 的 6.4–6.5 仍保留为阶段记录，下面是五种子汇总。

**干净基线（均值 ± 样本标准差，n=5，ACC %）**

| 聚合器 | 干净 ACC（n=5） |
|---|---:|
| FedAvg | 70.60±0.29 |
| Median | 66.25±1.20 |
| Trimmed Mean | 67.74±0.66 |
| Multi-Krum | 62.83±1.98 |
| FedTrust-Agg（`all`） | 67.18±0.57 |

**标签翻转与更新放大（均值 ± 样本标准差，n=5，ACC / ΔACC 为 % / 百分点）**

| 攻击 | 聚合器 | 攻击后 ACC | 配对 ΔACC | 逐 seed ΔACC（s0 / s1 / s2 / s3 / s4） |
|---|---|---:|---:|---:|
| 标签翻转 | FedAvg | 58.67±8.08 | −11.94±8.25 | −2.66 / −16.43 / −13.21 / −22.59 / −4.80 |
| 标签翻转 | Median | 61.25±2.10 | −5.00±2.16 | −2.46 / −5.24 / −6.59 / −7.52 / −3.19 |
| 标签翻转 | Trimmed Mean | 61.31±2.22 | −6.44±2.16 | −4.27 / −7.38 / −7.78 / −8.74 / −4.01 |
| 标签翻转 | Multi-Krum | 60.00±2.68 | −2.83±2.06 | −6.40 / −2.81 / −1.57 / −1.64 / −1.74 |
| 标签翻转 | FedTrust-Agg（`all`） | 63.58±3.05 | −3.60±3.09 | −0.39 / −4.70 / −5.76 / −6.90 / −0.26 |
| 更新放大 ×5 | FedAvg | 48.90±17.52 | −21.70±17.75 | −0.71 / −37.85 / −27.51 / −37.42 / −5.03 |
| 更新放大 ×5 | Median | 68.54±1.36 | +2.29±1.08 | +3.98 / +1.54 / +1.36 / +1.86 / +2.69 |
| 更新放大 ×5 | Trimmed Mean | 69.40±1.50 | +1.65±1.28 | +1.86 / +0.80 / +1.09 / +3.80 / +0.72 |
| 更新放大 ×5 | Multi-Krum | 61.25±2.81 | −1.59±0.87 | −1.49 / −2.81 / −0.67 / −2.05 / −0.91 |
| 更新放大 ×5 | FedTrust-Agg（`all`） | 67.85±0.93 | +0.67±0.99 | +2.30 / +0.16 / −0.12 / +0.10 / +0.90 |

**后门（均值 ± 样本标准差，n=5；ASR 的括号为五种子最小–最大，最后一列为逐 seed ASR）**

| 聚合器 | 后门攻击后 ACC | 配对 ΔACC | ASR（n=5） | 逐 seed ASR（s0 / s1 / s2 / s3 / s4） |
|---|---:|---:|---:|---:|
| FedAvg | 69.00±0.61 | −1.60±0.75 | 86.43±9.03（75.10–94.42） | 75.10 / 93.00 / 91.36 / 94.42 / 78.27 |
| Median | 64.58±1.84 | −1.67±1.18 | 73.89±2.66（69.47–76.41） | 76.41 / 74.57 / 75.26 / 73.77 / 69.47 |
| Trimmed Mean | 66.22±1.07 | −1.53±0.82 | 86.50±2.74（83.44–89.89） | 84.09 / 88.34 / 86.71 / 89.89 / 83.44 |
| Multi-Krum | 58.93±2.94 | −3.91±2.99 | 38.62±50.28（0.42–94.40） | 94.40 / 2.30 / 3.02 / 0.42 / 92.97 |
| FedTrust-Agg（`all`） | 66.12±1.12 | −1.06±0.94 | 88.06±1.27（86.36–89.26） | 87.08 / 88.94 / 88.69 / 89.26 / 86.36 |

- **标签翻转：五种聚合器、五颗种子的 25 个配对 ΔACC 全部为负。** 平均损失从 Multi-Krum 的 −2.83±2.06 pp 到 FedAvg 的 −11.94±8.25 pp；FedAvg 的标签翻转后 ACC 为 58.67±8.08%，五个种子中最低为 seed 3 的 47.98%，对应损失 −22.59 pp，说明只看 seed 0 的 −2.66 pp 会严重低估。FedTrust 攻击后 ACC 均值 63.58±3.05% 是五者中最高，但平均损失 −3.60±3.09 pp 与 Multi-Krum 的 −2.83±2.06 pp 的标准差重叠；n=5 仍不足以宣称总体排名或显著优劣。
- **更新放大：FedAvg 的损害强且高度依赖种子。** 五颗种子攻击后 ACC 依次为 69.70%、33.12%、43.30%、33.15%、65.23%，平均 48.90±17.52%，配对损失 −21.70±17.75 pp；seed 1–3 损失约 27–38 pp，seed 0、4 只降 0.71、5.03 pp。Median 和 Trimmed Mean 的五次配对差均为正（均值 +2.29±1.08、+1.65±1.28 pp），Multi-Krum 均为小负（−1.59±0.87 pp），FedTrust 四次略高、一次略低（+0.67±0.99 pp）。正值仅表示这几个同种子运行的 ACC 高于干净对照，不能说是攻击有益，也不能据此保证其他未测种子。
- **后门：没有聚合器在五个种子上稳定压低 ASR。** 五种聚合器的全部 25 个配对 ΔACC 都为负，平均损失 −1.06 至 −3.91 pp。FedAvg、Median、Trimmed Mean、FedTrust 的五种子 ASR 均值为 73.89%–88.06%，其中 FedTrust 均值最高（88.06±1.27%）且波动最小；Median 均值最低（73.89±2.66%）但也仍有约四分之三的攻击成功率。Multi-Krum 的五个 ASR 为 94.40%、2.30%、3.02%、0.42%、92.97%，三颗种子接近 0、两颗超过 92%，均值 38.62±50.28 pp、标准差大于均值，是明显的双峰/种子敏感，不能把低均值描述成稳定防御。
- **FedTrust 的 `all` 回退诊断在 n=5 下同样不能当作有效检测。** 干净、标签翻转、更新放大、后门的 5×20 轮中，回退轮数分别为 95、98、95、98（共 400 轮中 386 轮）。标签翻转的恶意回退前候选率五种子均为 0，更新放大为均值 2.5%、后门为 0；但最终 `flagged_rate_malicious` 均值仍分别有 2.0%、2.5%、2.0%，来源于少数未回退轮或回退后的最终候选盘，不是正常门控检出率。恶意平均聚合权重份额为标签翻转 14.77%（13.05–15.94%）、更新放大 22.22%（17.87–26.28%）、后门 21.88%（20.85–22.83%）；更新放大的恶意/良性余弦与范数比值也明显更高，但这些统计混合了回退后的入选结果，不能证明门控有效。进一步结论应查看 `fallback_used`、`pre_fallback_candidate_rate`、`flagged_rate` 和原始 `diagnostics.csv`，而不是只看单一 `flagged`。

综合 6.3–6.6：**全量 CIFAR-10 上，标签翻转对五种聚合器都造成一致的 ACC 损失；更新放大可严重损伤 FedAvg，但效应依种子而异；后门仍是主要风险，FedTrust 的 `all` 配置大部分轮次走回退，Multi-Krum 的后门 ASR 高度双峰；n=5 的均值仍只是描述统计，不是置信区间或显著性结论。** 五种子原始结果和逐轮诊断已保留在 `results/a_full_seeds34/`、`results/a_full_matrix_n5/`；旧 seeds 0–2 原始目录保持不变。本节的 CSV/README 只记录实验数据，不生成汇报文档或图表。

## 7. FedTrust-Agg：已实现流程与明确约定

这是与同目录流程图对应的“参考实现”，不是对原论文的逐字复现，也没有任何防御最优性的保证。记第 t 轮客户端 j 上传的扁平参数增量为 Δ_j = θ_j^{local} − θ^{global,(t−1)}，本轮参与数为 m。

1. **中位数范数裁剪**：`C_t = median_j ||Δ_j||₂`，`Δ̃_j = Δ_j · min(1, C_t / max(||Δ_j||₂, ε))`。
2. **几何中位数参考**：对裁剪后的更新求 Weiszfeld 几何中位数 `g_t = argmin_g Σ_j ||Δ̃_j − g||₂`。
3. **双通道证据**：余弦证据 `S_j = cos(Δ̃_j, g_t)`；距离 `d_j = ||Δ̃_j − g_t||₂`。
4. **距离阈值**：`τ_d = median_j d_j + k_d · 1.4826 · MAD_j(d_j)`，其中 MAD 以 `median_j |d_j − median(d)|` 计算。
5. **成对余弦投票**：`V_j = Σ_i 1[cos(Δ̃_j, Δ̃_i) ≥ c_v]`，包括自己的一票；候选集 `C_t = {j : V_j ≥ ceil(m/2) 且 d_j ≤ τ_d}`。若候选为空，回退到按后续一致性分数 `s_j` 最高的 `ceil(m/2)` 个客户端。
6. **一致性分数**：`s_j = 0.5 · (1 + S_j) / 2 + 0.5 · exp(−d_j / max(median_j d_j, ε))`。
7. **信誉更新**：服务器为每个客户端维护 `R_j`，初值 1。只对本轮被选为候选的客户端累加正向证据，其余客户端本轮不奖励（本轮衰减仍执行）：
   `R_j^(t) = λ · R_j^(t−1) + (1−λ) · 1[j ∈ C_t] · s_j`。
8. **加权聚合**：仅在候选集上做 softmax 型加权，`w_j ∝ R_j^(t) · exp((s_j − s_max) / T)`，候选外权重为 0，输出 `Δ_agg = Σ_j w_j Δ̃_j`，然后更新全局模型 `θ ← θ + Δ_agg`。

**两处与已有流程图字面不同的地方（重要）**：

- 流程图的 `S_j = cos(Δ̃_j, Δ̃_j) ≡ 1` 是退化公式。本代码把余弦通道解释为“更新向量与鲁棒几何中位数参考方向的余弦”，否则该通道没有区分能力。
- 流程图没有给出 `票数_j` 的阈值和“候选为空”的回退规则。本代码采用常见实现：成对余弦、含自己一票、严格多数 `ceil(m/2)`，空候选默认回退一致性 Top-K（`ceil(m/2)` 个）。对应可调参数为 `--vote-cos-threshold`、`--kd`、`--temperature`、`--reputation-lambda`，以及 `--ft-clip` / `--ft-votes` 开关便于消融。
- 为把“空候选回退”本身作为消融变量，可选 `--ft-fallback all`：它只改变空候选时的回退，让全部本轮客户端进入最终候选；非空候选的筛选逻辑不变。默认仍是 `top_half`。`all` 是诊断开关，不是新的防御算法；只有 `top_half` 与 `all` 的其余设置、种子完全相同，才可以把差异归因于回退规则。

报告里建议把上述内容写成“对原流程的形式化与工程化补全”，并在实验章节做消融，而不是把这里的具体阈值称为原方案固有设定。

其他实现细节：

- 恶意客户端由服务器按实验设定知道其编号（评估防御时通常如此假定），本框架不实现客户端身份隐私或安全聚合。
- 数据投毒只改变恶意客户端自己的本地训练样本视图：标签翻转对恶意客户端所有样本把标签加固定偏移；后门对按 `--backdoor-ratio` 随机选中的恶意本地样本在归一化空间右下角覆盖白色方块并把标签改为目标类；两者在同一客户端上互斥（代码中的 `elif`）。
- 后门评估使用在目标 patch 下真实标签≠目标类的测试样本，ASR=其中被预测为目标类的比例；它不要求样本在干净测试集上原本分类正确。非后门实验的 ASR 留空。
- 基线 `multi_krum` 未指定 `--krum-f` 时用“真实恶意数”作为已知上界 f（这是偏乐观的设定，报告应明说）；`median` / `trimmed_mean` 的逐坐标聚合在恶意客户端比例较高时可能失效，需要实验观察。
- `flagged`、TPR/FPR 诊断只对 `fedtrust` 有意义；其他基线没有异常标记，汇总中对应字段为空。`malicious_weight_share` 为恶意客户端在最终聚合权重中的占比（仅对实现权重的聚合器解释）。
- FedTrust 首轮所有客户端初始信誉都为 1，可能给首轮协同攻击较大初始权重；一轮成功率、跨轮信誉变化和最终模型性能要以实验为准。防御只看本轮/历史参数更新统计，不保证对“更新方向正常、仅依靠数据后门”的攻击有效，也不构成形式化鲁棒性证明。

### 新增的隐蔽更新攻击（用于方向 A 实验）

- `stealth`：LIE 启发式 shadow 更新。设本轮选中诚实客户端的原始（未做任何服务器端裁剪的）更新为 `Δ_i`，先计算其均值 `μ`、标准差 `σ`（无偏修正关闭），得到影子方向 `v = μ + z σ`；再把每个恶意更新都设为 `v` 缩放到预算 `q-quantile(||Δ_i||₂)` 以内（`z` 即 `--stealth-z`，`q` 即 `--stealth-budget-quantile`）。它是白盒、协同、更新方向与大小同时控制的黑盒代理，不是 LIE 论文的逐字复现，也不等同于自适应攻击。`z=0` 且 `q=0.5` 时接近“诚实均值方向 + 低范数”的最小扰动参照。
- `mimic`：每个恶意客户端复制本轮与其他诚实更新平均余弦最高的那个诚实客户端更新（并列时取范数较大者），全部恶意上传同一个向量。它模拟“搭便车/模仿中央客户端”的更新级安全盲区探针，只用于暴露防御失效模式，不是后门攻击。
- 二者均需要真实恶意标签来生成更新和评估，仅用于实验；选择逻辑在 `src/attacks.py`。`metrics.csv` 额外输出 `malicious_norm_ratio`（恶意平均范数/诚实范数中位数）、`malicious_cos_honest_mean`（恶意更新与诚实均值的方向余弦）、`malicious_max_benign_cos`（恶意与最相似诚实客户端的余弦）；`summary.json` 对应 `mean_*` 字段。
- 复现单次 `stealth` 预实验的示例：

```powershell
python -m src.train --dataset cifar10 --partition dirichlet --dirichlet-alpha 0.5 `
  --num-clients 8 --malicious-clients 2 --max-train-samples 12000 --max-test-samples 2000 `
  --attack stealth --stealth-z 1.0 --stealth-budget-quantile 0.5 --aggregation fedtrust `
  --rounds 8 --local-epochs 1 --device cpu --torch-threads 4 `
  --results-dir results/a_calib --run-name stealth_z1_q05_ft --overwrite
```

  把 `--attack mimic`（同时去掉 `--stealth-z/--stealth-budget-quantile`）即可跑中央模仿对照。短轮数、12k 训练样本、2k 测试样本的值仅用于 CPU 预实验，不应写成正式全量结论。

## 8. 输出文件与指标

每次运行在 `--results-dir/<run_name>/` 写入：

| 文件 | 内容 |
|---|---|
| `config.json` | 全部超参数、恶意客户端编号、实际设备、每客户端样本量/标签直方图 |
| `metrics.csv` | 每轮 `round,test_acc,asr,train_loss,elapsed_sec,num_selected,flagged_rate_malicious,flagged_rate_benign,pre_fallback_candidate_rate_malicious,pre_fallback_candidate_rate_benign,fallback_used,malicious_weight_share,malicious_norm_ratio,malicious_cos_honest_mean,malicious_max_benign_cos` |
| `diagnostics.csv` | 每轮每个被选客户端的范数、余弦、距离、票数、投票/距离门槛是否通过、回退前候选、回退后入选项、一致性、信誉、聚合权重、是否为恶意、flagged 与 fallback_used |
| `summary.json` | 最终干净准确率、最终 ASR、按轮/客户端汇总的恶意与良性 flagged 率、恶意权重/可见性均值、耗时、全部参数 |
| `global_model.pt` | 可选；加 `--save-model` 才保存 |

- `test_acc`：全局模型在干净测试集上的 top-1 准确率。
- `asr`：后门实验触发测试集上的攻击成功率；其他攻击留空。符号为“越高越脆弱”。
- `mean_flagged_rate_malicious`：FedTrust 下，所有包含恶意客户端的轮次中，恶意客户端被标 `flagged` 的比例的均值（TPR 的轮均值）。
- `mean_flagged_rate_benign`：FedTrust 下，良性客户端被标 `flagged` 的比例的均值（FPR 的轮均值）。
- `vote_ok`、`distance_ok`、`pre_fallback_candidate` 分别为复现“投票门槛通过”“距离门槛通过”及“回退前两门槛同时通过”。`fallback_used` 是本轮在回退前没有候选客户端；回退后，一致性最高的 `ceil(m/2)` 个客户端进入 `in_candidates`。
- 为兼容已有结果，`flagged = not in_candidates` 仍是“未进入最终聚合候选”的后回归状态；它**不等价于**“被投票或距离门槛判为异常”。判断正常筛选是否识别出某客户端，应看 `pre_fallback_candidate`，或直接看 `fallback_used` 与 `vote_ok` / `distance_ok`。非 FedTrust 聚合器的新诊断字段为空。
- `fallback_rounds` 为触发空候选回退的轮数；`mean_pre_fallback_candidate_rate_malicious` / `mean_pre_fallback_candidate_rate_benign` 为回退前候选比例的轮均值。
- `run_ft_gate.py` 的条件标签支持 `votes0p1_kd2p5`、`novotes_kd2p5` 及 `votes0p1_kd2p5_fball` 等写法；`analyze_ft_gate.py` 输出的 `run_level.csv` 会记录每轮实验的 `fallback_policy`，并按它分组。`fallback_policy` 只描述空候选回退，不能替代 `pre_fallback_candidate` 判断正常门控是否通过。

## 9. 还没有包含的内容（可在实验跑通后再扩展）

- 服务器端的独立验证集检测、DBSCAN/聚类、FLTrust、FLAME、FoolsGold、Aurora、Federated Averaging with Momentum 等更强防御或自适应攻击；
- 客户端采样下的信誉更新细节（当前只对采样到的客户端更新，未参与者的信誉保持上轮值）、多轮持续后门累积和不平衡数据实验；
- 按类别/客户端分布更细的 ASR、后门生存轮数、计算/通信开销测量；
- DP、安全聚合、隐私/鲁棒性的理论分析、真实医疗数据合规；
- 自动下载 CIFAR-10；
- 全量 CIFAR-10 × 5 种聚合 × 四种场景已补齐 **seeds 0–4（每格 n=5，共 100 条，见第 6.6 节）**；仍欢迎更多种子、置信区间/显著性检验和跨数据集复现，其余攻击/防御对比主要基于固定的 12,000/2,000 样本预算。n=5 也不足以给出总体排名或保证，更不能把单种子锚点或预实验数字直接当作总体结论。

## 10. 推荐的最小实验顺序

1. 放好 CIFAR-10，运行干净 FedAvg，确认测试准确率正常上升。
2. 固定其余参数，只跑 `label_flip`，比较 FedAvg 与 FedTrust-Agg 的 ACC 和 flagged 率。
3. 跑 `update --update-mode scale`（可再试 sign_flip / noise），比较聚合鲁棒性。
4. 跑 `backdoor`，画 ACC/ASR 双曲线；注意 FedTrust 只基于更新异常，不能先验假定对隐蔽后门一定有效。
5. 固定随机种子，做消融：`--no-ft-votes`（仅裁剪+范数/距离证据，不看成对投票）、`--no-ft-clip`、`--reputation-lambda 0` 等；记录 3 个种子的均值±标准差。
6. 用 `src/summarize_runs.py` 汇总原始 CSV，再按自己的汇报需要筛选和绘图。
