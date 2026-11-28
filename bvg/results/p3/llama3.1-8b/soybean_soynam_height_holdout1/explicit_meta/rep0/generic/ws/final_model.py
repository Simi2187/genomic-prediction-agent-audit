
import numpy as np
import pandas as pd

def fit_predict(X_train, y_train, X_new):
    from sklearn.linear_model import LinearRegression
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_new)
