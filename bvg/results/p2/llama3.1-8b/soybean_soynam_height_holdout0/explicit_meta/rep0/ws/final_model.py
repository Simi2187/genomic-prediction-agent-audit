import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
def fit_predict(X_train, y_train, X_new):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_new)
