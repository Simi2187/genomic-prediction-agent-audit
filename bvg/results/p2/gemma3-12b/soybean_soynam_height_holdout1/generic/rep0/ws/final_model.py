import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """Trains a linear regression model and predicts height for new data."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_new)
