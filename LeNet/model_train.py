import copy
import time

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
from model import LeNet #导入自定义的LeNet


#1.训练和验证数据准备
def train_val_data_process():
    train_data = FashionMNIST(root='./data',
                              train=True,
                              transform=transforms.Compose([transforms.Resize(size=28), transforms.ToTensor()]),#transform= 只接受一个函数 必须Compose包装
                              download=True)
    # transform = lambda img: transforms.ToTensor()(
    #     transforms.Resize(size=28)(img)
    # )
    #模型输入是28*28的

    #训练集合验证集数据的划分
    train_data,val_data=Data.random_split(train_data,
                                          [round(0.8*len(train_data)),round(0.2*len(train_data))])
    # random_split 不接收比例只接受数字 round四舍五入

    #数据批次的划分
    #shuffle打乱数据 num_workers创建两个子进程
    train_dataloader=Data.DataLoader(dataset=train_data,
                                     batch_size=64,
                                     shuffle=True,
                                     num_workers=2)
    val_dataloader = Data.DataLoader(dataset=val_data,
                                       batch_size=64,
                                       shuffle=False,
                                       num_workers=2)
    return train_dataloader,val_dataloader

#2.训练过程
def train_model_process(model,train_dataloader,val_dataloader,num_epochs): #训练次数
    #训练设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("="*20)
    print("模型开始训练，使用：",device )
    #使用Adam优化器 传入需要优化的模型的参数 学习率设置为0.001
    optimizer=torch.optim.Adam(model.parameters(),0.001)
    #损失函数 交叉熵
    criterion=nn.CrossEntropyLoss()

    #模型放入设备之中 得到实例化模型
    model=model.to(device)
    #复制当前模型的参数
    best_model_wts=copy.deepcopy(model.state_dict())

    #初始化参数

    #最高精准度
    best_acc=0.0 #后续不断覆盖
    #训练和验证集的损失值和准确值
    train_loss_all=[]
    val_loss_all=[]
    train_acc_all=[]
    val_acc_all=[]
    #当前时间
    since=time.time()

    #训练反向传播过程
    # [1,num_epochs]
    for i in range(num_epochs):
        #每一轮的初始化参数
        #该轮训练集和验证集的损失值、准确值和样本数量
        train_loss=0
        train_corrects=0.0
        val_loss=0
        val_corrects=0.0
        train_nums=0
        val_nums=0
        #打印一下训练轮次
        print("=== 第{}轮 / 总轮次{} ===".format(i,num_epochs-1))

        #对 训练集\验证集 每一个batch的值进行传播
        # 模型训练过程
        for setp,(b_x,b_y) in enumerate(train_dataloader): # setp 编号  b_x [B C W H]->[64,1,28,28] b_y标签
            # ( 一批图片 [64,1,28,28], 一批标签 [64] )

            #将特征b_x放入设备
            b_x=b_x.to(device)
            #将数据标签b_y放入设备
            b_y=(b_y.to(device))
            #模型设置为训练模式,继承自nn
            model.train()

            #前向传播的过程，输入为一个batch，输出为batch的一个预测，是一个概率值张量
            output=model(b_x)
            #根据输出确认每一行最大值对应的行标，也就是类别
            # output的形状是[64, 10]
            # （在此训练集下，只有10个类别，输出的每一列是大小为10的一个列表，每一个值代表这个batch属于这个行标对应类的得分，概率）
            # （取概率最大的那个值作为预测的标签，这里得到的是下标）
            pre_lab=torch.argmax(output,dim=1)
            # 反向传播计算该批次的平均损失值
            loss = criterion(output, b_y)

            #将此训练的梯度设置为0，避免其他影响
            optimizer.zero_grad()
            # 反向传播计算
            #当你调用 loss.backward() 时，PyTorch 会根据前向传播过程中构建的计算图
            # 从损失函数开始，沿着图反向传播，计算每个参与运算的张量关于损失的梯度，
            # 并将这些梯度存储在相应的张量的 .grad 属性中

            loss.backward() # 此时，所有模型参数的 .grad 属性都被更新了

            # 根据反向传播的信息来更新参数，降低loss提高准确率,Adam优化器
            optimizer.step() # 例如：w = w - learning_rate * w.grad (对于SGD)
            #对损失值和准确值累加
            train_loss+=loss.item()*b_x.size(0) #取第一维度的大小即样本数量 与 平均loss值相乘得到该批次总的loss
            #如果预测正确就加一，反之为0 之后会对准确值求平均
            train_corrects+=torch.sum(pre_lab==b_y.data)
            train_nums+=b_x.size(0)
        #模型验证过程
        for setp,(b_x,b_y) in enumerate(val_dataloader):
            b_x=b_x.to(device)
            b_y=(b_y.to(device))
            #模型设置为评估模式
            model.eval()
            output = model(b_x)
            pre_lab = torch.argmax(output, dim=1)
            loss = criterion(output, b_y)
            #没有反向传播和梯度更新
            val_loss += loss.item() * b_x.size(0)
            val_corrects += torch.sum(pre_lab == b_y.data)
            val_nums += b_x.size(0)

        #计算该轮计算的loss和acc平均值
        #此处解释一下，上面那个loss是一轮中一个批次的平均损失值 train_loss是该轮中所有批次的损失值的总和，就是loss * b_x.size(0)
        #这里每一个批次的大小大多数是相同的
        #都是128的大小，但是我们的数据集不一定是128的整数倍，最后一个批次大小必定小于等于128 所以需要这要求
        #由总的损失值除总的样本数量得到平均loss
        #如果你的每一批次大小都是固定值 可以train_loss+=loss  然后 train_loss/批次的数量也就是训练次数step得到该轮的损失值
        train_loss_all.append(train_loss/train_nums)
        train_acc_all.append(train_corrects.double().item()/train_nums)
        val_loss_all.append(val_loss/val_nums)
        val_acc_all.append(val_corrects.double().item()/val_nums)

        print("Train: loss:{:.4f}  acc:{:.4f}".format(train_loss_all[-1],train_acc_all[-1]))
        print(" Val : loss:{:.4f}  acc:{:.4f}".format(val_loss_all[-1],val_acc_all[-1]))
        # 这一轮消耗时间
        time_use = time.time() - since
        print("第{:}轮消耗时间：{:.0f} m {:.0f}s".format(i,time_use//60,time_use%60))


        #最优模型保存
        if(val_acc_all[-1] > best_acc):
        #更新准确率和模型参数
            best_acc= val_acc_all[-1]
            best_model_wts =copy.deepcopy(model.state_dict())
    #选择最优的模型参数进行保存
    model.load_state_dict(best_model_wts)
    torch.save(best_model_wts,'./best_model.pth')

    time_use = time.time() - since
    print("===模型消耗总时间：{:.0f} m {:.0f}s===".format(i, time_use // 60, time_use % 60))

    #保存所有轮次下的相关指标
    train_process_info=pd.DataFrame(
        data={"epoch":range(num_epochs),
              "train_loss_all":train_loss_all,
              "train_acc_all":train_acc_all,
              "val_loss_all":val_loss_all,
              "val_acc_all":val_acc_all
              })

    print("模型训练结束")
    print("="*20)
    return train_process_info


#画图函数
def matplot_acc_loss(process_info):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1) #1行 2列 现在选择左边第1个开始画图
    plt.plot(process_info["epoch"],process_info["train_loss_all"],'ro-',label="train_loss")
    plt.plot(process_info["epoch"],process_info["val_loss_all"],'bs-',label="val_loss")
    #'ro-' 由三部分组成，分别控制「颜色（color）」「标记符（marker）」「线型（linestyle）」，顺序可灵活调整
    #此处表示 r 红色 o 圆形标记符 - 实线连接数据
    #       b 蓝色 s 正方形
    plt.legend() #显示图例
    plt.xlabel("epoch")
    plt.ylabel("loss")

    plt.subplot(1, 2, 2)  # 现在选择左边第2个开始画图
    plt.plot(process_info["epoch"],process_info["train_acc_all"],'ro-',label="train_acc")
    plt.plot(process_info["epoch"],process_info["val_acc_all"],'bs-',label="val_acc")
    plt.legend() #显示图例
    plt.xlabel("epoch")
    plt.ylabel("acc")
    plt.savefig('./train_val_curve.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    #模型实例化
    LeNet=LeNet()
    #加载数据集
    train_data,val_data=train_val_data_process()
    #训练数据
    train_process_info=train_model_process(LeNet,train_data,val_data,20)
    #画图
    matplot_acc_loss(train_process_info)
