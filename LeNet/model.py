import torch
from torch import  nn
from torchsummary import summary

#模型继承nn中的Module类，这是所有自定义模型基类
# 需重写__init__（定义层）和forward（定义前向传播逻辑）方法。
class LeNet(nn.Module):
    #模型的初始化参数定义
    def __init__(self):
        super(LeNet,self).__init__()    #调用父类的初始化方法

        #第一层是输入层，输入28*28(通道数1)
        #第二层是卷积层 卷积核5*5*1（通道数6） 调用nn库中的卷积类Conv 二维使用2d
        self.c1=nn.Conv2d(in_channels=1,out_channels=6,kernel_size=5,padding=2,stride=1) # [B C W H]->[-1,6,28,28]
        self.sig=nn.Sigmoid()
        #第三层平均池化层 二维调用2，三维调用nn.AvgPool3d
        self.s3=nn.AvgPool2d(kernel_size=2,stride=2)
        #第四层是卷积层 卷积核为5*5*6（通道数16）
        self.c4=nn.Conv2d(in_channels=6,out_channels=16,kernel_size=5)#padding=0,stride=1 默认参数
        #第五层是平均池化层
        self.s5=nn.AvgPool2d(kernel_size=2,stride=2)

        #这里有一个Flatten平展操作，需要平展层
        self.flatten=nn.Flatten()
        #第6-8是全连接层 线性层
        self.f6=nn.Linear(in_features=400,out_features=120)
        self.f7=nn.Linear(in_features=120,out_features=84)
        self.f8=nn.Linear(in_features=84,out_features=10)

    #前向传播forward的定义
    def forward(self,input):
        out2=self.sig(self.c1(input))
        out3=self.s3(out2)
        out4=self.sig(self.c4(out3))
        out5=self.s5(out4)

        out5=self.flatten(out5)
        out6=self.f6(out5)
        out7=self.f7(out6)
        final_out=self.f8(out7)
        return final_out

if __name__ == '__main__':
    #之前的运行设备设置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    #模型实例化，放在设备之中
    test_model=LeNet().to(device)
    #测试参数
    print(summary(test_model,(1,28,28)))
