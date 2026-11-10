import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split  #划分数据
from sklearn.preprocessing import PolynomialFeatures  #构建多项式特征
from sklearn.linear_model import LinearRegression  #线性回归模型
from sklearn.metrics import mean_squared_error  #均方根误差


#1.读取数据（生成数据）
x = np.linspace(-3, 3, 300).reshape(-1, 1)
y = np.sin(x) + np.random.uniform(-0.5,0.5, size=300).reshape(-1, 1)
#画散点图
fig,ax = plt.subplots(1,3,figsize=(15,4))
ax[0].scatter(x, y, color='y')
ax[1].scatter(x, y, color='y')
ax[2].scatter(x, y, color='y')

#2.划分数据集
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

#3.定义模型
model = LinearRegression()

##欠拟合
#特征工程(etc.)
x_train1 = x_train
x_test1 = x_test
#4.训练模型
model.fit(x_train,y_train)#监督学习
#查看
print(model.coef_)
print(model.intercept_)
#画线
ax[0].plot(x,model.predict(x),color='r')

#5.测试，计算误差
y_pred = model.predict(x_test)
test_loss = mean_squared_error(y_test,y_pred)
train_loss = mean_squared_error(y_train,model.predict(x_train))
ax[0].text(-3,1,test_loss)
ax[0].text(-3,1.3,train_loss)

#正好拟合
#特征工程
poly5 = PolynomialFeatures(degree=5)
x_train2 = poly5.fit_transform(x_train)
x_test2 = poly5.transform(x_test)
#4.训练模型

model.fit(x_train2,y_train)#监督学习

#查看

ax[1].plot(x,model.predict(poly5.transform(x)),color='r')
#过拟合
#特征工程
poly20 = PolynomialFeatures(degree=20)
x_train3 = poly20.fit_transform(x_train)
x_test3 = poly20.transform(x_test)
#4.训练模型

model.fit(x_train3,y_train)#监督学习
#查看
ax[2].plot(x,model.predict(poly20.transform(x)),color='r')
#5.测试，计算误差
y_pred3 = model.predict(x_test3)
test_loss3 = mean_squared_error(y_test,y_pred3)
train_loss3 = mean_squared_error(y_train,model.predict(x_train3))
ax[2].text(-3,1,test_loss3)
ax[2].text(-3,1.3,train_loss3)
print(model.coef_)
print(model.intercept_)
#画线




plt.show()