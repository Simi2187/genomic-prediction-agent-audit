
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression on the full training data and return predictions for X_new.
    """
    model = Ridge(alpha=1.0, fit_intercept=True, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
