import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn import preprocessing


from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree

df = pd.read_csv("class5_randomforest/student-mat.csv")

print(df.head())
print(df.size, df.shape)
print(df.info())

encoder = preprocessing.LabelEncoder()

for column in df.columns:
    df[column] = encoder.fit_transform(df[column])

print(df.head())

y=df["G3"]
X = df.drop(["G3"],axis=1)
print(X.head(),y.head())

x_train, x_test, y_train, y_test = train_test_split(X,y,train_size=0.8)

randomtree = RandomForestClassifier()
randomtree.fit(x_train,y_train)

prediction = randomtree.predict(x_test)
print(accuracy_score(y_test,prediction))
print(classification_report(y_test,prediction))

single_tree = randomtree.estimators_[2]
plt.figure(figsize=(20,10))
plot_tree(
    single_tree,
    max_depth=5,
    feature_names=X.columns,
    class_names = [str(c) for c in randomtree.classes_],
    rounded=True,
    fontsize=10,
    filled=True
)
plt.title("Single tree from random tree classifier")
plt.show()
