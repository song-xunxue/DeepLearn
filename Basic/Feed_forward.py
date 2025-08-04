import numpy as np
# 定义激活函数（例如Sigmoid函数）
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def Leaky_relu(x, negative_slope=0.01):
    return np.where(x >= 0, x, negative_slope * x)

# 初始化参数
def initialize_parameters(n_x, n_h, n_y):
    # 2,3,1
    W1 = np.random.randn(n_h, n_x) * 0.01
    b1 = np.zeros((n_h, 1)) #n_h×1的全0数组
    W2 = np.random.randn(n_y, n_h) * 0.01
    b2 = np.zeros((n_y, 1))
    #print("初始化参数为：",W1,b1,W2,b2)
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
# 前向传播函数
def forward_propagation(X, parameters):
    # 获取参数
    W1 = parameters["W1"]
    b1 = parameters["b1"]
    W2 = parameters["W2"]
    b2 = parameters["b2"]
    # 计算隐藏层的线性部分
    Z1 = np.dot(W1, X) + b1
    # 应用激活函数
    A1 = sigmoid(Z1)
    # 计算输出层的线性部分
    Z2 = np.dot(W2, A1) + b2
    # 应用激活函数
    A2 = sigmoid(Z2)
    # 存储中间变量
    cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}
    return A2

if __name__ == "__main__":
    # 示例输入
    X = np.array([[1, 2], [3, 4]])
    parameters = initialize_parameters(2, 3, 1)
    # 执行前向传播
    A2 = forward_propagation(X, parameters)
    print("预测输出：", A2)
