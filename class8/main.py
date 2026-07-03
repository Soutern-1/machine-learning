import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt

metadata = pd.read_csv("class7_imDB_recommendation/movies_metadata.csv",low_memory=False)
keywords = pd.read_csv("class7_imDB_recommendation/keywords.csv")
credits = pd.read_csv("class7_imDB_recommendation/credits.csv")

# print(metadata.info())
print(keywords.info())
print("***********\n\n\n**************")
print(credits.info())
movies = metadata[["id","genres","title","overview","vote_count","vote_average"]]
# print(movies.head())

# converting id into numeric and removing any trailing spaces
movies["id"] = pd.to_numeric(movies["id"],errors="coerce")
movies = movies.dropna(subset=["id"])

movies["vote_count"] = pd.to_numeric(movies["vote_count"],errors="coerce")
movies = movies.dropna(subset=["vote_count"])

movies["vote_average"] = pd.to_numeric(movies["vote_average"],errors="coerce")
movies = movies.dropna(subset=["vote_average"])

# Converting all (numeric) objects into integers
movies["id"] = movies["id"].astype(int)
movies["vote_count"] = movies["vote_count"].astype(int)
movies["vote_average"] = movies["voute_average"].astype(int)

keywords["id"] = keywords["id"].astype(int)
credits["id"] = credits["id"].astype(int)


# merging values from keywords and credits into movies


