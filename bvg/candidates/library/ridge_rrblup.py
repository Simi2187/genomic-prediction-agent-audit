"""Baseline: ridge regression on centred markers (rrBLUP / GBLUP equivalent), alpha by efficient LOO."""
import numpy as np
from sklearn.linear_model import RidgeCV


def fit_predict(X_train, y_train, X_test):
    mu = X_train.mean(axis=0)
    m = RidgeCV(alphas=np.logspace(1, 6, 21) * X_train.shape[1] / 1e4)
    m.fit(X_train - mu, y_train)
    return m.predict(X_test - mu)
