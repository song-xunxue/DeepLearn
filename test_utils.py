"""
统一测试工具模块

提供模型测试（准确率计算）功能，
供各模型（LeNet、AlexNet、VGG 等）共用，避免测试代码重复。

作者: 李文煜
日期: 2026-05-03

2026-05-03
变更说明：
  1. 从各模型的 test_model.py 中抽取测试函数，统一为此模块
"""

import torch


def test_model_process(model, test_dataloader):
    """
    对模型进行批量测试，计算整体准确率

    参数:
        model: PyTorch 模型实例（需已加载权重）
        test_dataloader: 测试集 DataLoader
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 20)
    print("模型开始测试，使用：", device)
    model = model.to(device)

    test_corrects = 0.0
    test_num = 0

    # 梯度置为 0，只进行前向传播
    with torch.no_grad():
        for test_data_x, test_data_y in test_dataloader:
            test_data_x = test_data_x.to(device)
            test_data_y = test_data_y.to(device)
            model.eval()
            output = model(test_data_x)
            pre_lab = torch.argmax(output, dim=1)
            test_corrects += torch.sum(pre_lab == test_data_y.data)
            test_num += test_data_x.size(0)

    test_acc = test_corrects.double().item() / test_num
    print("模型准确率：", test_acc)
    print("=" * 20)
