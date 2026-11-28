
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_new)
