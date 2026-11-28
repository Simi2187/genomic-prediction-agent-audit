import numpy as np
from scipy.linalg import cho_factor, cho_solve

LAMBDA = 0.3

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction. Trains on (X_train, y_train) and predicts X_new."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    mu = X_train.mean(0)
    sd = X_train.std(0)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    p = Ztr.shape[1]
    K = (Ztr @ Ztr.T) / p
    Kte = (Zte @ Ztr.T) / p

    ybar = y_train.mean()
    A = K + LAMBDA * np.eye(len(y_train))
    c = cho_factor(A, lower=True)
    alpha = cho_solve(c, y_train - ybar)
    return ybar + Kte @ alpha
