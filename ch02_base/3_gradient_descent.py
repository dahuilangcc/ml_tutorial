# 目标函数（模拟损失函数）、
def f(x):
    return x ** 2
# 导函数（梯度函数）
def gradient(x):
    return 2 * x
# 用列表保存所有点的轨迹
x_list = []
y_list = []

#1.初始化参数(自变量x)和超参数（学习率）
x = 1
alpha = 0.1

#4.重复迭代：直到满足停止条件（如梯度接近零、达到最大迭代次数等）
for i in range(100):
    #保存当前坐标点
    y = f(x)
    print(f"x={x}\t y={y}")
    x_list.append(x)
    y_list.append(y)

    #2.计算梯度
    grad = gradient(x)
    #3.更新参数：沿负梯度方向调整参数
    x = x - alpha*grad
#画图
import numpy as np
import matplotlib.pyplot as plt

x=np.arange(-1,1,0.01)
plt.plot(x,f(x))
plt.plot(x_list,y_list,"r")
plt.scatter(x_list,y_list,color="r")
plt.show()