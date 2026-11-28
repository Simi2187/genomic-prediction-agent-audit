
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    """
    model = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        Ridge(alpha=1.0, random_state=42)
    )
    model.fit(X_train, y_train)
    return model.predict(X_new)
