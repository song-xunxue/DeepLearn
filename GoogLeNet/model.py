import torch
from torch import nn
from torchsummary import summary

class Inception(nn.Module):
    def __init__(self,in_channels,c1,c2,c3,c4):
        # super(Inception, self).__init__()
        super().__init__()
        self.ReLU = nn.ReLU()

        self.p1=nn.Conv2d(in_channels=in_channels,out_channels=c1,kernel_size=1)

        self.p2_1=nn.Conv2d(in_channels=in_channels,out_channels=c2[0],kernel_size=1)
        self.p2_2=nn.Conv2d(in_channels=c2[0],out_channels=c2[1],kernel_size=3,padding=1)

        self.p3_1=nn.Conv2d(in_channels=in_channels,out_channels=c3[0],kernel_size=1)
        self.p3_2=nn.Conv2d(in_channels=c3[0],out_channels=c3[1],kernel_size=5,padding=2)

        self.p4_1=nn.MaxPool2d(kernel_size=3,stride=1,padding=1)
        self.p4_2=nn.Conv2d(in_channels=in_channels,out_channels=c4,kernel_size=1,padding=0)



    def forward(self,input):
        y1=self.ReLU(self.p1(input))

        y2=self.ReLU(self.p2_1(input))
        y2=self.ReLU(self.p2_2(y2))

        y3=self.ReLU(self.p3_1(input))
        y3=self.ReLU(self.p3_2(y3))

        y4=self.p4_1(input)
        y4=self.ReLU(self.p4_2(y4))

        return torch.cat((y1,y2,y3,y4),1) # (B C H W) dim=1 在channels维度上融合



class GoogLeNet(nn.Module):
    def __init__(self,Inception):
        super(GoogLeNet,self).__init__()

        #输入(B C H W) = (B 3 224 224)->(B 1 224 224)
        #这里适配数据集改为输入通道为1
        self.block1=nn.Sequential(
            # nn.Conv2d(in_channels=3,out_channels=64,kernel_size=7,stride=2,padding=3), # (BCWH)=(B 64 112 112)
            nn.Conv2d(in_channels=1,out_channels=64,kernel_size=7,stride=2,padding=3), # (BCWH)=(B 64 112 112)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3,stride=2,padding=1), #(BCWH)=(B 64 56 56)
        )

        self.block2=nn.Sequential(
            nn.Conv2d(in_channels=64,out_channels=64,kernel_size=1,stride=1,padding=0), # (B 64 56 56)
            nn.ReLU(),
            nn.Conv2d(in_channels=64,out_channels=192,kernel_size=3,stride=1,padding=1), # (B 192 56 56)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3,stride=2,padding=1), #(B 192 28 28)
        )
        self.block3=nn.Sequential(
            Inception(in_channels=192,c1=64, c2=[64,128], c3=[16,32],c4=32), #(B 64+128+32+32=256,28,28)
            Inception(in_channels=256,c1=128,c2=[128,192],c3=[32,96],c4=64), #(B,480,28,28)
            nn.MaxPool2d(kernel_size=3,stride=2,padding=1), #(B,480,14,14)
        )

        self.block4=nn.Sequential(
            Inception(480, 192, (96,208),  (16,48), 64), #(B,512,14,14)
            Inception(512, 128, (128,256), (24,64), 64), #(B,512,14,14)
            Inception(512, 160, (112,224), (24,64), 64), #(B,512,14,14)
            Inception(512, 112, (144,288), (32,64), 64), #(B,528,14,14)
            Inception(528, 256, (160,320), (32,128), 128), #(B,832,14,14)
            nn.MaxPool2d(kernel_size=3,stride=2,padding=1), #(B,832,7,7)
        )
        self.block5=nn.Sequential(
            Inception(832, 256, (160, 320), (32, 128), 128),  # (B,832,7,7)
            Inception(832, 384, (192, 384), (48, 128), 128),  # (B,1024,7,7)
            # nn.AvgPool2d(kernel_size=7,stride=1,padding=0), # (B,1024,1,1)
            nn.AdaptiveAvgPool2d(output_size=(1, 1)), # 现代写法,自动计算卷积核大小
            nn.Flatten(),
            nn.Linear(in_features=1024, out_features=10)
        )

        #参数初始化
        for layer in self.modules():
            #卷积层
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)
            #全连接层
            elif isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, 0, 0.01) #mean 正态分布 std标准差
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

    def forward(self, x):
        y=self.block1(x)
        y=self.block2(y)
        y=self.block3(y)
        y=self.block4(y)
        y=self.block5(y)
        return y

if __name__=='__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    #模型实例化，放在设备之中
    test_model=GoogLeNet(Inception).to(device)
    #测试参数
    print(summary(test_model,(1,224,224)))