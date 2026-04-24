import numpy as np
import matplotlib.pyplot as plt

ind_var = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1,1)
# reshaping all into one column
dep_var = np.array([2000,3000,4000,5000,6000,7000,8000,9000,10000,11000])

# ======================================
from sklearn.linear_model import LinearRegression
lr = LinearRegression()

# giving data to train the model
lr.fit(ind_var,dep_var)

# making prediction for a specific value of indp variable trial
prediction = lr.predict([[2]])
print(prediction[0])

plt.scatter(
    x=ind_var,
    y=dep_var,
    
)
plt.plot(ind_var,lr.predict(ind_var))
plt.xlabel("month")
plt.ylabel("sales")
plt.show()
