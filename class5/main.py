import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn import preprocessing
from sklearn.tree import DecisionTreeClassifier, plot_tree
import seaborn as sns

df = pd.read_csv("class5_decisiontree/cars.csv")
print(df.info(), df.size)

labelencoder = preprocessing.LabelEncoder()

# PROCESSING STRINGS INTO INT
# LABEL ENCODER ASSINGS EACH UNIQUE VALUE AND ASSIGNS IT TO AN INTEGER
for column in df.columns:
    df[column] =labelencoder.fit_transform(df[column])

print(df.head())

# defining features and targets

y=df["acceptability"]
# drop the Y column, so X takes everything

X = df.drop(["acceptability"],axis=1)

print(X.head,y.head)
x_train, x_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# DECISION TREE CLASSIFIER

classifier = DecisionTreeClassifier(max_depth=4,random_state=42)
classifier.fit(x_train,y_train)

# prediction

y_predict = classifier.predict(x_test)

# GRAPH

plt.figure(figsize=(20,10))
# 
# sns.heatmap()
plot_tree(classifier,
          feature_names=X.columns,
          class_names=[str(c) for c in classifier.classes_],
          filled=True,
          rounded=True,
          fontsize=10
          )

plt.title("Decision tree visualisation")
plt.show()
