
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions
