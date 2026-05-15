from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.datasets import load_iris
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt


# Loading data set from sklearn
dataset = load_iris()
X = dataset.data
y = dataset.target
# print(X)

# converting data (X) into dataframe

df = pd.DataFrame(data=X,columns=dataset.feature_names)
df["species"] = y # 0 = setosa, 1=versicolor, 2=virginica
print(df.head())

x_train, x_test, y_train, y_test = train_test_split(X,y,train_size=0.8,test_size=0.2,random_state=42)

knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(x_train,y_train)

# predict

y_predict = knn_model.predict(x_test)
print(" ")
print(accuracy_score(y_test,y_predict))
print(classification_report(y_test,y_predict,target_names=dataset.target_names))

distance,index = knn_model.kneighbors(x_test)

plt.figure(
    figsize = (10,6)   
)
plt.scatter(
    x_test[:,0],
    x_test[:,1]
)

for i in range(len(x_test)):
    for j in index[i][1:]:
        plt.plot([x_test[i][0],x_test[j][0]],[x_test[i][1],x_test[j][1]])

plt.xlabel("Sepal length")
plt.ylabel("Sepal width")
plt.show()
