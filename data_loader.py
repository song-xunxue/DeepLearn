"""
统一数据加载模块

提供 FashionMNIST 数据集的加载、划分和 DataLoader 创建功能，
供各模型（LeNet、AlexNet、VGG 等）共用，避免数据加载代码重复。

作者: 李文煜
日期: 2026-05-03

2026-05-03
变更说明：
  1. 从各模型的 model_train.py / test_model.py 中抽取数据加载逻辑，统一为此模块

2026-05-04
变更说明：
  1. 数据集统一存放在项目根目录 DeepLearn/data/，各模型通过 data_root='../data' 引用
"""

from torchvision.datasets import FashionMNIST
from torchvision import transforms
import torch.utils.data as Data


def train_val_data_process(resize_size=28, batch_size=64, data_root='./data'):
    """
    加载 FashionMNIST 训练数据，按 80/20 划分训练集和验证集，返回 DataLoader

    参数:
        resize_size (int): 图像缩放尺寸，不同模型要求不同
            - LeNet: 28
            - AlexNet: 227
            - VGG: 224
        batch_size (int): 每个批次的样本数量，默认 64（VGG 建议 32）
        data_root (str): 数据集下载/缓存目录，默认 './data'

    返回:
        tuple: (train_dataloader, val_dataloader) 训练集和验证集的 DataLoader
    """
    train_data = FashionMNIST(
        root=data_root,
        train=True,
        transform=transforms.Compose([
            transforms.Resize(size=resize_size),
            transforms.ToTensor()
        ]),
        download=True
    )

    # 训练集和验证集按 80%:20% 划分
    train_data, val_data = Data.random_split(
        train_data,
        [round(0.8 * len(train_data)), round(0.2 * len(train_data))]
    )

    # 数据批次划分
    train_dataloader = Data.DataLoader(
        dataset=train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )
    val_dataloader = Data.DataLoader(
        dataset=val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    return train_dataloader, val_dataloader


def test_data_process(resize_size=28, data_root='./data'):
    """
    加载 FashionMNIST 测试数据（逐样本），返回 DataLoader

    参数:
        resize_size (int): 图像缩放尺寸，需与训练时一致
        data_root (str): 数据集下载/缓存目录，默认 './data'

    返回:
        DataLoader: 测试集 DataLoader，batch_size=1
    """
    test_data = FashionMNIST(
        root=data_root,
        train=True,
        transform=transforms.Compose([
            transforms.Resize(size=resize_size),
            transforms.ToTensor()
        ]),
        download=True
    )

    test_dataloader = Data.DataLoader(
        dataset=test_data,
        batch_size=1,
        shuffle=True,
        num_workers=0
    )
    return test_dataloader
