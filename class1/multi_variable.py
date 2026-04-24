import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

features = np.array([[800,6],[1100,3],[900,12],[1400,1],[1250,2],[900,5],[1600,6],[1400,1],[1550,2]])
price = np.array([72000,107000,89800,139000,12300,89500,154000,139000,153000])

lr = LinearRegression()
lr.fit(features,price)

house_data = [[1000,1]]

print(lr.predict(house_data))
