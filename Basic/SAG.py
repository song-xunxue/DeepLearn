import numpy as np
def sag_gradient_descent(loss_function, initial_params, learning_rate, num_iterations, batch_size, data):
    """
    SAG梯度下降算法实现
    :param loss_function: 损失函数
    :param initial_params: 初始参数
    :param learning_rate: 学习率
    :param num_iterations: 迭代次数
    :param batch_size: 批次大小
    :param 数据集
    :return: 最终参数
    """
    params = initial_params
    N = len(data)
    v = [np.zeros_like(initial_params) for _ in range(N)]  # 存储每个样本的旧梯度

    for _ in range(num_iterations):
        # 随机选择一个样本
        index = np.random.randint(0, N)
        x, y = data[index]

        # 计算当前样本的梯度
        gradient = loss_function(x, y, params)

        # 更新旧梯度
        v[index] = gradient

        # 计算平均梯度
        average_gradient = sum(v) / N + gradient / N

        # 更新参数
        params -= learning_rate * average_gradient

    return params


# 示例损失函数（均方误差）
def mse_loss(x, y, params):
    y_pred = np.dot(x, params)
    return y_pred - y


# 示例数据集
data = [
    (np.array([1, 2]), 3),
    (np.array([2, 3]), 5),
    (np.array([3, 4]), 7)
]

# 初始参数
initial_params = np.array([0.5, 0.5])

# 调用SAG算法
final_params = sag_gradient_descent(mse_loss, initial_params, learning_rate=0.01, num_iterations=1000, batch_size=1,
                                    data=data)
print("最终参数:", final_params)
