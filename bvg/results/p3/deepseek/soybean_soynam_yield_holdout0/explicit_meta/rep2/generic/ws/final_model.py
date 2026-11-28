
import numpy as np
from numpy.linalg import solve

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Zt = (X_train - mu) / sd
    Zn = (X_new - mu) / sd

    m = Zt.shape[1]
    # Additive genomic relationship matrices
    Gtt = Zt @ Zt.T / m
    Gnt = Zn @ Zt.T / m

    alpha = 0.2
    n = Gtt.shape[0]
    ymean = y_train.mean()
    A = Gtt + alpha * np.eye(n)
    b = solve(A, y_train - ymean)
    return Gnt @ b + ymean
