"""
统一训练工具模块

提供模型训练循环和 loss/acc 曲线可视化功能，
供各模型（LeNet、AlexNet、VGG 等）共用，避免训练代码重复。

作者: 李文煜
日期: 2026-05-03

2026-05-03
变更说明：
  1. 从各模型的 model_train.py 中抽取训练循环和画图函数，统一为此模块
"""

import copy
import time

import pandas as pd
import torch
from torch import nn

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


def train_model_process(model, train_dataloader, val_dataloader, num_epochs):
    """
    模型训练与验证的完整流程

    使用 Adam 优化器（lr=0.001）+ CrossEntropyLoss，
    每轮进行训练和验证，自动保存最优模型权重到 best_model.pth。

    参数:
        model: PyTorch 模型实例（如 LeNet、AlexNet、VGG）
        train_dataloader: 训练集 DataLoader
        val_dataloader: 验证集 DataLoader
        num_epochs (int): 训练轮次

    返回:
        DataFrame: 包含每轮 train_loss, train_acc, val_loss, val_acc 的记录表
    """
    # 训练设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 20)
    print("模型开始训练，使用：", device)

    # 使用 Adam 优化器，学习率 0.001
    optimizer = torch.optim.Adam(model.parameters(), 0.001)
    # 损失函数：交叉熵
    criterion = nn.CrossEntropyLoss()

    # 模型放入设备
    model = model.to(device)
    # 复制当前模型参数（用于保存最优模型）
    best_model_wts = copy.deepcopy(model.state_dict())

    # 初始化记录变量
    best_acc = 0.0
    train_loss_all = []
    val_loss_all = []
    train_acc_all = []
    val_acc_all = []
    since = time.time()

    # 训练反向传播过程
    for i in range(num_epochs):
        # 每轮初始化
        train_loss = 0
        train_corrects = 0.0
        val_loss = 0
        val_corrects = 0.0
        train_nums = 0
        val_nums = 0
        print("=== 第{}轮 / 总轮次{} ===".format(i, num_epochs - 1))

        # ---- 训练阶段 ----
        for step, (b_x, b_y) in enumerate(train_dataloader):
            b_x = b_x.to(device)
            b_y = b_y.to(device)
            model.train()

            # 前向传播
            output = model(b_x)
            pre_lab = torch.argmax(output, dim=1)
            loss = criterion(output, b_y)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 累加损失和准确数
            train_loss += loss.item() * b_x.size(0)
            train_corrects += torch.sum(pre_lab == b_y.data)
            train_nums += b_x.size(0)

        # ---- 验证阶段 ----
        for step, (b_x, b_y) in enumerate(val_dataloader):
            b_x = b_x.to(device)
            b_y = b_y.to(device)
            model.eval()
            output = model(b_x)
            pre_lab = torch.argmax(output, dim=1)
            loss = criterion(output, b_y)

            val_loss += loss.item() * b_x.size(0)
            val_corrects += torch.sum(pre_lab == b_y.data)
            val_nums += b_x.size(0)

        # 计算本轮平均 loss 和 acc
        train_loss_all.append(train_loss / train_nums)
        train_acc_all.append(train_corrects.double().item() / train_nums)
        val_loss_all.append(val_loss / val_nums)
        val_acc_all.append(val_corrects.double().item() / val_nums)

        print("Train: loss:{:.4f}  acc:{:.4f}".format(train_loss_all[-1], train_acc_all[-1]))
        print(" Val : loss:{:.4f}  acc:{:.4f}".format(val_loss_all[-1], val_acc_all[-1]))

        time_use = time.time() - since
        print("第{:}轮消耗时间：{:.0f} m {:.0f}s".format(i, time_use // 60, time_use % 60))

        # 保存最优模型
        if val_acc_all[-1] > best_acc:
            best_acc = val_acc_all[-1]
            best_model_wts = copy.deepcopy(model.state_dict())

    # 加载并保存最优模型
    model.load_state_dict(best_model_wts)
    torch.save(best_model_wts, './best_model.pth')

    time_use = time.time() - since
    print("===模型消耗总时间：{:.0f} m {:.0f}s===".format(time_use // 60, time_use % 60))

    # 汇总训练指标
    train_process_info = pd.DataFrame(data={
        "epoch": range(num_epochs),
        "train_loss_all": train_loss_all,
        "train_acc_all": train_acc_all,
        "val_loss_all": val_loss_all,
        "val_acc_all": val_acc_all
    })

    print("模型训练结束")
    print("=" * 20)
    return train_process_info


def matplot_acc_loss(process_info, save_path='./train_val_curve.png'):
    """
    绘制训练和验证的 loss/acc 曲线并保存为图片

    参数:
        process_info (DataFrame): train_model_process 返回的训练指标表
        save_path (str): 图片保存路径，默认 './train_val_curve.png'
    """
    plt.figure(figsize=(12, 4))

    # loss 曲线
    plt.subplot(1, 2, 1)
    plt.plot(process_info["epoch"], process_info["train_loss_all"], 'ro-', label="train_loss")
    plt.plot(process_info["epoch"], process_info["val_loss_all"], 'bs-', label="val_loss")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss")

    # acc 曲线
    plt.subplot(1, 2, 2)
    plt.plot(process_info["epoch"], process_info["train_acc_all"], 'ro-', label="train_acc")
    plt.plot(process_info["epoch"], process_info["val_acc_all"], 'bs-', label="val_acc")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("acc")

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
