import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

X = np.array([10,20,30,40,50,60,70,80,90,100]).reshape(-1,1)
Y = np.array([1000,2500,5000,8000,9000,10000,9000,7900,6000,5600])

lr = LinearRegression()
lr.fit(X,Y)
print(lr.predict([[40]]))

# originan x,y
plt.scatter(
    x=X,
    y=Y
)

plt.plot(X,lr.predict(X))

pf1 = PolynomialFeatures(2)
X_poly = pf1.fit_transform(X)
# transform x to fit 2nd degree polynomial
lr.fit(X_poly,Y)
# train using new polynomial x values and y values
print(lr.predict(pf1.transform([[40]])))

plt.plot(X,lr.predict(X_poly))

pf2 = PolynomialFeatures(3)
X_cubic = pf2.fit_transform(X)
lr.fit(X_cubic,Y)


plt.plot(X,lr.predict(X_cubic))

plt.legend()
plt.show()



