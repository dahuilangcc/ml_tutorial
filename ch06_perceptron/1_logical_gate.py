#实现感知机（二输入）
# class Perceptron:
#     def __init__(self, w1, w2,theta):
#         self.w1 = w1
#         self.w2 = w2
#         self.theta = theta
#     def predict(self, x1,x2):
#         #加权求和
#         res = self.w1*x1 + self.w2*x2
#         #做判断
#         if res <= self.theta:
#             return 0
#         else:
#             return 1
# if __name__ == '__main__':
#     #1.与门
#     and_gate =Perceptron(0.5,0.5,0.7)
#     print(and_gate.predict(0,0))
#     print(and_gate.predict(1,0))
#     print(and_gate.predict(0,1))
#     print(and_gate.predict(1,1))
import numpy as np


class Perceptron:
    # w为长度为2的向量，ndarry[w1,w2],b为标量
    def __init__(self,w,b):
        self.w = w
        self.b = b
    # x为长度为2的向量，ndarry[x1,x2]
    def predict(self,x):
        # 加权求和
        res = self.w @ x + self.b
        # 跟阈值做判断
        if res <= 0:
            return 0
        else:
            return 1
if __name__ == '__main__':
    x1 = np.array([0,0])
    x2 = np.array([1,0])
    x3 = np.array([0,1])
    x4 = np.array([1,1])
    #1. 与门
    and_gate = Perceptron(np.array([0.5,0.5]), -0.7)
    print("与门真值表输出")
    print(and_gate.predict(x1))
    print(and_gate.predict(x2))
    print(and_gate.predict(x3))
    print(and_gate.predict(x4))

    #与非门
    nand_gate = Perceptron(np.array([-0.5, -0.5]), 0.7)
    print("与非门真值表输出")
    print(nand_gate.predict(x1))
    print(nand_gate.predict(x2))
    print(nand_gate.predict(x3))
    print(nand_gate.predict(x4))

    #或门
    or_gate = Perceptron(np.array([0.5, 0.5]), -0.2)
    print("或门真值表输出")
    print(or_gate.predict(x1))
    print(or_gate.predict(x2))
    print(or_gate.predict(x3))
    print(or_gate.predict(x4))

    #异或门
    def XOR(x):
        s1 = nand_gate.predict(x)
        s2 = or_gate.predict(x)
        y = and_gate.predict(np.array([s1,s2]))
        return y
    print("异或门真值表输出")
    print(XOR(x1))
    print(XOR(x2))
    print(XOR(x3))
    print(XOR(x4))