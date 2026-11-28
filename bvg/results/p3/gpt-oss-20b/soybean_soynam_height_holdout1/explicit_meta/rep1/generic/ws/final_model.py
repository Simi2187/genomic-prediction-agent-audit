
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on X_train, y_train and predict on X_new.
    """
    model = Ridge(alpha=1.0, random_state=0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
