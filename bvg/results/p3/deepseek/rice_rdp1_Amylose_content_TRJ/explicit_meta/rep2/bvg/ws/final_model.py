import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=float); y_train = np.asarray(y_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    mu = X_train.mean(0); sd = X_train.std(0); sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd; Xte = (X_new - mu) / sd
    # strong, fixed regularization for robust cross-population transfer
    return Ridge(alpha=10000.0).fit(Xtr, y_train).predict(Xte)
