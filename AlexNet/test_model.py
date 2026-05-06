"""
AlexNet 模型测试脚本

使用公共数据加载和测试工具模块，仅保留模型特有的配置参数。

作者: 李文煜
日期: 2026-05-03

2026-05-03
变更说明：
  1. 重构：数据加载、测试功能改用公共模块 data_loader / test_utils
"""

import sys
import os

# 将项目根目录加入模块搜索路径，以导入公共模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from model import AlexNet
from data_loader import test_data_process
from test_utils import test_model_process


if __name__ == '__main__':
    model = AlexNet()
    # 加载模型参数
    model.load_state_dict(torch.load('best_model.pth'))

    test_data = test_data_process(resize_size=227, data_root='../data')

    # 批量准确率测试
    # test_model_process(model, test_data)

    # 逐样本预测
    lab_list = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        for b_x, b_y in test_data:
            b_x = b_x.to(device)
            b_y = b_y.to(device)

            output = model(b_x)
            pre_lab = torch.argmax(output, dim=1)
            result = pre_lab.item()
            lab = b_y.item()
            print("预测值：", lab_list[result], "----真实值", lab_list[lab])
