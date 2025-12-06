from torchvision.datasets import FashionMNIST
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib
matplotlib.use('TkAgg') #高版本matplotlib库的问题，强制使用后端
import matplotlib.pyplot as plt

#下载数据，需要等待一会

if __name__ == '__main__':
    #PyTorch 的 DataLoader 在多进程加载数据时，默认使用 fork 方法启动子进程，
    # 而 Windows 系统不支持 fork，因此会抛出RuntimeError错误。
    import multiprocessing
    multiprocessing.freeze_support()#保证多进程的启动
    # 下载数据，需要等待一会
    train_data = FashionMNIST(root='./data',
                              train=True,
                              transform=transforms.Compose([transforms.Resize(size=224), transforms.ToTensor()]),
                              download=True)
#处理数据，64一捆
    train_loder=Data.DataLoader(dataset=train_data,batch_size=64,shuffle=True,num_workers=4)

#获得第一个batch数据
    for step,(b_x,b_y) in enumerate(train_loder):
        if step>0:
            break
    # 移除四维张量的一维并转化为numpy数组
    # 这里假设 b_x 的形状为 (64, 1 , 224 , 224)，经过 squeeze() 后变为 (64, 224, 224)
    batch_x=b_x.squeeze().numpy()
    batch_y=b_y.numpy()
    class_label=train_data.classes
    # print(class_label)
    # ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    #可视化 一个batch的图像
    plt.figure(figsize=(12,5))
    for ii in np.arange(len(batch_y)):
        plt.subplot(4 , 16, ii + 1)
        plt.imshow(batch_x[ii,:,:],'gray')
        plt.title(class_label[batch_y[ii]],size=10)
        plt.axis("off")
        plt.subplots_adjust(wspace=0.05)
    plt.show()

