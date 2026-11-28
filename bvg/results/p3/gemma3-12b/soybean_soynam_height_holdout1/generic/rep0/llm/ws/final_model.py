import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """Trains a ridge regression model and predicts height for new data."""
    model = Ridge(alpha=0.1)  # Add ridge regularization
    model.fit(X_train, y_train)
    return model.predict(X_new)
