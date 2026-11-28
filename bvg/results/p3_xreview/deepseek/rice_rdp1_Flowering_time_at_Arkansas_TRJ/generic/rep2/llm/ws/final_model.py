
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    p = X_train.shape[1]
    gamma = 1.0 / p
    lam = 0.1
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd
    K = rbf_kernel(Ztr, gamma=gamma)
    Kte = rbf_kernel(Zte, Ztr, gamma=gamma)
    yc = y_train - y_train.mean()
    alpha = np.linalg.solve(K + lam * np.eye(len(y_train)), yc)
    return Kte @ alpha + y_train.mean()
