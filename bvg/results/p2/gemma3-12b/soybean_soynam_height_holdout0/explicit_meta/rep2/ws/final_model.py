
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model on X_train and y_train and predicts
    the height for X_new.
    """
    model = Ridge(alpha=1000.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
