import pandas as pd
import torch
from torch import  nn
from torchvision.datasets import FashionMNIST
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
from model import AlexNet #导入自定义的LeNet



def test_data_process():
    test_data = FashionMNIST(root='./data',
                              train=True,
                              transform=transforms.Compose([transforms.Resize(size=227), transforms.ToTensor()]),
                              download=True)

    #数据批次的划分
    test_dataloader=Data.DataLoader(dataset=test_data,
                                     batch_size=1,
                                     shuffle=True,
                                     num_workers=0)
    return test_dataloader


def test_model_process(model,test_dataloader): #训练次数
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 20)
    print("模型开始测试，使用：", device)
    # 模型放入设备之中 得到实例化模型
    model = model.to(device)

    # 初始化参数

    # 最高精准度
    best_acc = 0.0  # 后续不断覆盖
    # 测试集的和准确值
    test_corrects = 0.0
    test_num=0

    #梯度置为0，只进行前向传播
    with torch.no_grad():
        for test_data_x,test_data_y in test_dataloader:
            test_data_x=test_data_x.to(device)
            test_data_y=test_data_y.to(device)
            #模型设为验证模式
            model.eval()
            #前向传播
            output=model(test_data_x)
            pre_lab=torch.argmax(output,dim=1)
            test_corrects+=torch.sum(pre_lab == test_data_y.data)
            test_num+=test_data_x.size(0)

    #计算最后的准确率
    test_acc=test_corrects.double().item() /test_num
    print("模型准确率：",test_acc)
    print("=" * 20)

if __name__== "__main__":
    model=AlexNet()
    #加载模型参数
    model.load_state_dict(torch.load('best_model.pth'))

    test_data=test_data_process()
    # test_model_process(model,test_data)
    labList= ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        for b_x,b_y in test_data:
            b_x=b_x.to(device)
            b_y=b_y.to(device)

            output=model(b_x)
            pre_lab=torch.argmax(output,dim=1)
            result=pre_lab.item()
            lab=b_y.item()
            print("预测值：",labList[result],"----真实值",labList[lab])
