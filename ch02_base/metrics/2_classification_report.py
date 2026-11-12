from sklearn.datasets import make_classification  # 自动生成分类数据集
from sklearn.model_selection import train_test_split  # 划分数据集
from sklearn.linear_model import LogisticRegression  # 逻辑回归，分类模型
from sklearn.metrics import classification_report,roc_auc_score  # 分类评估报告, roc-auc值

# 1. 生成数据集
X,y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)
# 2. 划分训练集和测试集
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
# 3. 定义分类模型，逻辑回归
model = LogisticRegression()
# 4. 训练模型
model.fit(x_train, y_train)
# 5. 预测
y_pred = model.predict(x_test)
y_proba = model.predict_proba(x_test)
# 6. 生成评估报告
report = classification_report(y_test, y_pred)
print(report)
# 7. AUC值
auc = roc_auc_score(y_test,y_proba[:,1])
print(auc)