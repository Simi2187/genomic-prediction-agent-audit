
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model (alpha=1.0) on X_train, y_train
    and return predictions for X_new.
    """
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
