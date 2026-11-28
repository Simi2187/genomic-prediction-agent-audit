
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on the full training set and predict yields for X_new.
    """
    model = RidgeCV(alphas=np.logspace(-3, 3, 10))
    model.fit(X_train, y_train)
    return model.predict(X_new)
