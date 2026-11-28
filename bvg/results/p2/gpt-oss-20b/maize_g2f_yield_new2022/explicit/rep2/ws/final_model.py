
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    Returns a numpy array of predictions.
    """
    model = Ridge(alpha=1.0, random_state=42, max_iter=10000)
    model.fit(X_train, y_train)
    return model.predict(X_new)
