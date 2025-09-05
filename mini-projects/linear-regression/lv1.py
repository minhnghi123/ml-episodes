import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# read the file
data = pd.read_csv('../../student-mat.csv', sep=';')

# get the g2 and g3
df = data[['G2','G3']]

# prepare data for the sklearn
x = df[['G2']]
y = df['G3']

# train and test
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)

model = LinearRegression()
model.fit(x_train,y_train)

# print("Coefficients: \n", model.coef_)
# print("Intercept: \n", model.intercept_)

score = model.score(x_test,y_test)
# print("R^2 score: ", score)

# Let's draw scatter plot + linear line

plt.scatter(x_test,y_test,color="blue",label="Actual")

y_pred = model.predict(x_test)

plt.plot(x_test,y_pred,color="red", label="Predicted")
plt.xlabel("G2")
plt.ylabel("G3")
plt.legend()

plt.show()