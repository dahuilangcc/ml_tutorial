import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split  #划分数据
from sklearn.preprocessing import PolynomialFeatures  #构建多项式特征
from sklearn.linear_model import LinearRegression,Lasso,Ridge  #线性回归模型,Lasso回归，岭回归
from sklearn.metrics import mean_squared_error  #均方根误差
plt.rcParams["font.sans-serif"] = ["KaiTi"]
plt.rcParams["axes.unicode_minus"] = False

#1.读取数据（生成数据）
x = np.linspace(-3, 3, 300).reshape(-1, 1)
y = np.sin(x) + np.random.uniform(-0.5,0.5, size=300).reshape(-1, 1)
#画散点图
fig,ax = plt.subplots(2,3,figsize=(15,4))
ax[0,0].scatter(x, y, color='y')
ax[0,1].scatter(x, y, color='y')
ax[0,2].scatter(x, y, color='y')

#2.划分数据集
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

#3.特征工程
poly20 = PolynomialFeatures(degree=20)
x_train = poly20.fit_transform(x_train)
x_test = poly20.transform(x_test)

#4.定义模型
model = LinearRegression()

##不加正则化

#5.训练模型
model.fit(x_train,y_train)#监督学习
#查看
ax[0,0].plot(x,model.predict(poly20.transform(x)),color='r')
#6.测试，计算误差
y_pred1 = model.predict(x_test)
test_loss1 = mean_squared_error(y_test,y_pred1)
ax[0,0].text(-3,1.1,f"测试集均方误差：{test_loss1:.4f}")
#显示所有系数的柱状图
ax[1,0].bar(np.arange(21), model.coef_.reshape(-1))
##加入L1正则化
#4.定义模型
model = Lasso(alpha=0.01)

#5.训练模型
model.fit(x_train,y_train)#监督学习
#查看
ax[0,1].plot(x,model.predict(poly20.transform(x)),color='r')
#6.测试，计算误差
y_pred2 = model.predict(x_test)
test_loss2 = mean_squared_error(y_test,y_pred2)
ax[0,1].text(-3,1.1,f"测试集均方误差：{test_loss2:.4f}")
#显示所有系数的柱状图
ax[1,1].bar(np.arange(21), model.coef_.reshape(-1))

##加入L2正则化
#4.定义模型
model = Ridge(alpha=0.5)

#5.训练模型
model.fit(x_train,y_train)#监督学习
#查看
ax[0,2].plot(x,model.predict(poly20.transform(x)),color='r')
#6.测试，计算误差
y_pred3 = model.predict(x_test)
test_loss3 = mean_squared_error(y_test,y_pred3)
ax[0,2].text(-3,1.1,f"测试集均方误差：{test_loss3:.4f}")
#显示所有系数的柱状图
ax[1,2].bar(np.arange(21), model.coef_.reshape(-1))




plt.show()