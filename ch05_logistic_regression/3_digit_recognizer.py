import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression

#1. 加载数据集
dataset = pd.read_csv("../data/train.csv")

#显示一张图片
# digit_image = dataset.iloc[10, 1:].values.reshape(28, 28)
# plt.imshow(digit_image,cmap="gray")
# plt.show()

#2. 划分数据集
X = dataset.drop("label", axis=1)
y = dataset["label"]
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

#3.特征工程（归一化）
scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#4.定义模型
model = LogisticRegression(max_iter=1000)

#5. 模型训练
model.fit(x_train, y_train)

#6. 模型评估
accuracy = model.score(x_test, y_test)
print(accuracy)

#7. 输入一张图片预测
digit = x_test[123].reshape(1, -1)
digit_image = digit.reshape(28, 28)
y_pred = model.predict(digit_image)
print(f"预测结果：{y_pred},正确标签：{y_test.iloc[123]}")
#画图
plt.imshow(digit_image,cmap="gray")
plt.show()

proba = model.predict_proba(digit)
print(proba)