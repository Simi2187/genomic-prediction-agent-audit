import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model with cross-validated alpha
    and return predictions for X_new.
    """
    alphas = [0.1, 1.0, 10.0]
    ridge = RidgeCV(alphas=alphas, cv=3,
                    scoring='neg_mean_squared_error')
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)