
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    """
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 5), cv=3)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
