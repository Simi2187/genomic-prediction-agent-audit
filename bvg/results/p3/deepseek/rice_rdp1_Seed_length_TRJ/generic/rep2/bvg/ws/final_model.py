
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()
    X_new = np.asarray(X_new, dtype=float)
    mu = X_train.mean(axis=0)
    model = Ridge(alpha=1000.0)
    model.fit(X_train - mu, y_train)
    return model.predict(X_new - mu)
