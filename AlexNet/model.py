import torch
from torch import  nn
from torchsummary import summary

#模型继承nn中的Module类，这是所有自定义模型基类
# 需重写__init__（定义层）和forward（定义前向传播逻辑）方法。
class AlexNet(nn.Module):
    #模型的初始化参数定义
    def __init__(self):
        super(AlexNet,self).__init__()    #调用父类的初始化方法
        self.ReLu = nn.ReLU()

        #第一层是输入层，输入227*227*3 3RGB (通道数3)  这是彩色图的输入 而数据集是灰度图使用1通道
        #第二层是卷积层 卷积核11*11*3 96channels
        # self.c2=nn.Conv2d(3,96,kernel_size=11,stride=4)
        self.c2=nn.Conv2d(1,96,kernel_size=11,stride=4)
        self.s3=nn.MaxPool2d(kernel_size=3,stride=2)
        self.c4=nn.Conv2d(96,256,kernel_size=5,stride=1,padding=2)
        self.s5=nn.MaxPool2d(kernel_size=3,stride=2)
        self.c6=nn.Conv2d(256,384,kernel_size=3,stride=1,padding=1)
        self.c7=nn.Conv2d(384,384,kernel_size=3,stride=1,padding=1)
        self.c8=nn.Conv2d(384,256,kernel_size=3,stride=1,padding=1)
        self.s9=nn.MaxPool2d(kernel_size=3,stride=2)

        #全连接层
        self.flatten=nn.Flatten()
        self.f10=nn.Linear(256*6*6,4096)
        self.f11=nn.Linear(4096,4096)
        self.f12=nn.Linear(4096,10)

    #前向传播forward的定义
    def forward(self,input):
        x=self.ReLu(self.c2(input))
        x=self.s3(x)

        x=self.ReLu(self.c4(x))
        x=self.s5(x)
        x=self.c6(x)
        x=self.c7(x)

        x=self.ReLu(self.c8(x))
        x=self.s9(x)

        out=self.flatten(x)
        out=self.f10(out)
        out=self.f11(out)
        final_out=self.f12(out)
        return final_out

if __name__ == '__main__':
    #之前的运行设备设置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    #模型实例化，放在设备之中
    test_model=AlexNet().to(device)
    #测试参数
    print(summary(test_model,(1,227,227)))