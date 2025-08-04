import Feed_forward as forward
import numpy as np
from copy import deepcopy
#L2损失值
def L2_loss(preputs,outputs):
    return np.mean(np.square(preputs - outputs))

def backward_propagation(inputs,outputs,parameters,lr=0.1):
    # 使用深拷贝创建对象
    original_weights = deepcopy(parameters)
    temp_weights = deepcopy(parameters)
    updated_weights = deepcopy(parameters)
    #原始损失值
    original_loss=L2_loss(inputs,outputs)
    # 解释见上照片
    for i, layer in enumerate(original_weights):
        for index,_ in np.ndenumerate(temp_weights[layer]):
            #修改权重
            temp_weights[layer][index] += 0.01
            #print("ori-temp",original_weights,temp_weights)
            temp_outputs = forward.forward_propagation(inputs, temp_weights)
            #print("第一次输出",outputs,"第二次输出",temp_outputs)
            loss_puls=L2_loss(outputs,temp_outputs)
            # 计算梯度变化引起的损失值
            grad = (loss_puls - original_loss) / 0.01
            # 通过损失变化来更新参数，grad为正代表损失值上升，说明参数上升损失上升，通过-=降低参数，反之亦然
            updated_weights[layer][index] -= grad * lr
    return updated_weights


if __name__ == "__main__":
        # 示例输入
        X = np.array([[1, 3], [2, 4]])
        #参数
        parameters = forward.initialize_parameters(2, 3, 1)
        # 执行前向传播
        A2 = forward.forward_propagation(X, parameters)
        print("预测输出：", A2)
        output= [[0.60050735,0.60050474]]
        print("真实输出：",output)
        print("原始参数:",parameters['W1'])
        updated_weights=backward_propagation(X,output,parameters,lr=0.01)
        print("更新参数：",updated_weights['W1'])
        temput = forward.forward_propagation(X, updated_weights)
        loss=L2_loss(output,temput)
        print("更新输出：",temput)
        print("原始loss",loss)
        i=1
        while(100*loss>3):
            i+=1
            updated_weights = backward_propagation(X, output, updated_weights, lr=0.1)
            print(f"第{i:}次参数：", updated_weights['W1'])
            temput = forward.forward_propagation(X, updated_weights)
            print(f"第{i:}次输出：", temput)
            loss = L2_loss(output, temput)
            print(f"第{i:}次损失值：", loss)
            print("-"*10)
            if(i==1000):
                break
        print("最终参数：", updated_weights['W1'])
        print("最终输出：", temput)


