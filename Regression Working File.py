import pandas as pd
import numpy as np
import sklearn
import matplotlib.pyplot as plt
from sklearn import linear_model
from sklearn.utils import shuffle


data = pd.read_csv("student-mat.csv",sep=";")
data = data[["G1","G2","G3","studytime","failures","absences"]]

predict = "G3"
X = np.array(data.drop([predict],axis=1))
y = np.array(data[predict])

X_train, X_test, y_train, y_test  = sklearn.model_selection.train_test_split(X,y,test_size=0.1)

linear = linear_model.LinearRegression()
linear.fit(X_train,y_train)
acc = linear.score(X_test,y_test)

predictions = linear.predict(X_test)

plt.scatter(y_test,predictions,label="Predicted Values")
plt.plot([min(y_test),max(y_test)],[min(y_test),max(y_test)],color="red",label="Duong y = x")
plt.xlabel("True values")
plt.ylabel("Predictions")
plt.title("Predicted vs Actual G3")
plt.legend()
plt.show()