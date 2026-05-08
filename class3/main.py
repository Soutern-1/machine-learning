import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

df = pd.read_csv("/Users/sutirthrajesh/Documents/vs/machine learning/class3_logistic_regression/titanic.csv")

df1 = df[["Survived","Pclass","Age","Sex"]]
print(df1.head())

df1["Sex"] = df1["Sex"].map({"male":0,"female":1})
print(df1.head())

X=df1[["Pclass","Age","Sex"]]
y=df1["Survived"]

# spltting data for training and testing
x_train, x_test, y_train, y_test = train_test_split(X,y,test_size=0.2,train_size=0.8)

# creating the model
lr_model = LogisticRegression()

# training model
lr_model.fit(x_train,y_train)

# predicting
y_predict = lr_model.predict(x_test)

# accuracy score
print(accuracy_score(y_test,y_predict))

# confusion matrix
confusion = confusion_matrix(y_test,y_predict)
confusion_plot = ConfusionMatrixDisplay(confusion)
confusion_plot.plot()
plt.show()

# testing with out own data
passenger = [[3,10,1],[3,10,0],[1,3,0]]
print(lr_model.predict(passenger))
