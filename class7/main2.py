import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn import svm
from sklearn import datasets

# Loading dataset
cancer_dict = datasets.load_breast_cancer()
cancer_data = pd.DataFrame(cancer_dict.data,columns=cancer_dict.feature_names)

# feature is the list of columns needed to make a prediction and the outcome / target column(s)

cancer_data["is_cancer"]=cancer_dict.target

# print(cancer_data.head())
# print(cancer_data.info())

y = cancer_data["is_cancer"]
X = cancer_data.drop("is_cancer",axis=1)
x_train, x_test, y_train, y_test = train_test_split(X,y,train_size=0.8)


svm_classifier = svm.SVC(kernel="linear",probability=True)
svm_classifier.fit(x_train, y_train)
prediction = svm_classifier.predict(x_test)
print(accuracy_score(y_test,prediction))
print(classification_report(y_test, prediction))

print("1st section run successfully")

# PCA - principle component analysis
# Takes values and breaks it down to points that can be drawn on a graph
# ---------------
pca = PCA(n_components=2)
newX = pca.fit_transform(X)
x_train, x_test, y_train, y_test = train_test_split(newX,y,train_size=0.8)
newSVM = svm.SVC(kernel="linear")
newSVM.fit(x_train,y_train)
new_pred = newSVM.predict(x_test)
# print(accuracy_score(y_train,new_pred))
# print(classification_report(y_train,new_pred))

x_min= newX[:,0].min()-1
x_max = newX[:,0].max()+1
y_min= newX[:,1].min()-1
y_max = newX[:,1].max()+1
# creating grid mesh
horizontal, vertical = np.meshgrid(np.arange(x_min,x_max,0.02),np.arange(y_min,y_max,0.02))

predicted = newSVM.predict(np.c_[horizontal.ravel(),vertical.ravel()])
predicted = predicted.reshape(horizontal.shape)

plt.figure(
figsize=(12,8)
)
plt.contourf(horizontal,vertical,predicted)
plt.scatter(newX[:,0],newX[:,1],c=y)

plt.xlabel("Principle component 1")
plt.ylabel("Principle component 2")
plt.title("SVM Cancer analysis")
plt.show()
