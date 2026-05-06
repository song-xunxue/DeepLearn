"""
AlexNet 模型训练脚本

使用公共数据加载和训练工具模块，仅保留模型特有的配置参数。

作者: 李文煜
日期: 2026-05-03

2026-05-03
变更说明：
  1. 重构：数据加载、训练循环、画图功能改用公共模块 data_loader / train_utils
"""

import sys
import os
import multiprocessing

# 将项目根目录加入模块搜索路径，以导入公共模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model import AlexNet
from data_loader import train_val_data_process
from train_utils import train_model_process, matplot_acc_loss


if __name__ == '__main__':
    multiprocessing.freeze_support()

    # 模型实例化
    model = AlexNet()

    # 加载数据集（AlexNet 输入尺寸 227x227，batch_size=64）
    train_data, val_data = train_val_data_process(resize_size=227, batch_size=64, data_root='../data')

    # 训练数据
    train_process_info = train_model_process(model, train_data, val_data, 20)

    # 画图
    matplot_acc_loss(train_process_info)
