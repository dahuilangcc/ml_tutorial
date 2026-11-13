#%%
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder # 标准化缩放器和独热编码器
from sklearn.compose import ColumnTransformer # 列转换器
from sklearn.neighbors import KNeighborsClassifier
import joblib
from sklearn.model_selection import GridSearchCV
#1.加载数据集
df = pd.read_csv("../data/heart_disease.csv")
#%%
#2.数据清洗
df.dropna(inplace=True)
df.info()
print(df.head())
#%%
#3.划分特征和标签
X = df.drop("是否患有心脏病",axis=1)
y = df["是否患有心脏病"]

#4.数据集划分
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
#%%
#5.特征工程（特征转换）
# 数值型特征
numerical_features = ["年龄", "静息血压", "胆固醇", "最大心率", "运动后的ST下降", "主血管数量"]
# 类别型特征
categorical_features = ["胸痛类型", "静息心电图结果", "峰值ST段的斜率", "地中海贫血"]
# 二元特征
binary_features = ["性别", "空腹血糖", "运动性心绞痛"]
# 创建列转换器
column_transformer = ColumnTransformer(transformers=[
    ("num",StandardScaler(),numerical_features),
    ("cat",OneHotEncoder(drop="first"),categorical_features),
    ("bin","passthrough",binary_features),
])
# 执行特征转换
x_train =  column_transformer.fit_transform(x_train)
x_test = column_transformer.transform(x_test)

print(x_train.shape,x_test.shape)
#%%
#6. 定义分类模型（KNN）
knn = KNeighborsClassifier(n_neighbors=3)
#%%
#7.训练模型
knn.fit(x_train,y_train)
#%%
#8.评估模型
score = knn.score(x_test,y_test)
#%%
#9.模型保存
joblib.dump(knn, "knn_model")
#%%
#10. 加载模型做预测
knn_loaded = joblib.load("knn_model")
y_pred = knn_loaded.predict(x_test[10:11])
print(y_pred,y_test[10])
#%%
#11,超参数调优
knn = KNeighborsClassifier()
#定义网格参数
param_grid = {"n_neighbors":list(range(1,16)),"p":[1,2,3],"weights":["uniform","distance"]}

#创建 GridSearchCV对象
gridSearch_CV = GridSearchCV(estimator=knn,param_grid = param_grid,cv=10)

#模型训练+交叉验证
gridSearch_CV.fit(x_train,y_train)
#打印结果
print(pd.DataFrame(gridSearch_CV.cv_results_).to_string())
print(gridSearch_CV.best_estimator_)
print(gridSearch_CV.best_params_)
print(gridSearch_CV.best_score_)
 
#%%
