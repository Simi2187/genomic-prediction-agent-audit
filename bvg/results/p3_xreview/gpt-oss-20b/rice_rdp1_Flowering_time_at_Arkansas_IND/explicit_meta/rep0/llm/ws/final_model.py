import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    """
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=0))
    model.fit(X_train, y_train)
    return model.predict(X_new)
