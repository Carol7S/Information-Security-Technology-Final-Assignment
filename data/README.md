# 数据目录

框架不自动下载数据。**当前工作区已完成准备**：用户提供的 `cifar-10-python.tar.gz` 已解压到 `data/cifar10/` 并通过 `load_cifar10` 校验，形状、数据类型和每类样本数均符合预期，不需要再次下载或解压。若迁移项目或需要重建数据目录，请准备 **CIFAR-10 Python 版本**，解压后让目录如下：

```text
data/
└── cifar10/
    └── cifar-10-batches-py/
        ├── batches.meta
        ├── data_batch_1
        ├── data_batch_2
        ├── data_batch_3
        ├── data_batch_4
        ├── data_batch_5
        └── test_batch
```

也可把 `batches.meta` 和七个数据文件直接放到 `data/cifar10/` 下；两者任选其一。

不要把 `cifar-10-batches-py` 再套一层同名子目录；读取器直接查找上述这些文件。

快速自检（需要先安装 `torch`）：

```powershell
python -c "from src.data import load_cifar10; x, y, xt, yt = load_cifar10('data/cifar10'); print(x.shape, y.shape, xt.shape, yt.shape, x.dtype)"
```

预期看到：`torch.Size([50000, 3, 32, 32]) torch.Size([50000]) torch.Size([10000, 3, 32, 32]) torch.Size([10000]) torch.uint8`。

说明：CIFAR-10 在本项目中是联邦图像分类的受控实验基准，不是医学影像数据。若以后改用 MedMNIST，需要替换本目录的读取与归一化逻辑并重新跑实验，不能直接沿用这里的医学结论。
