import numpy as np

def _sqdist(A, B):
    return np.maximum(0, (A*A).sum(1)[:,None] + (B*B).sum(1)[None,:] - 2.0*A@B.T)

def fit_predict(X_train, y_train, X_new):
    """RBF kernel ridge regression on centered SNP genotypes (0/1/2).

    A broad kernel (gamma=0.5/p) and moderate regularization (lam=0.1) are used
    because the model is intended for predicting a genetic group not represented
    in training; a broad kernel extrapolates better across populations than a
    very local one."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu

    p = Xtr.shape[1]
    lam = 0.1
    gamma = 0.5

    K = np.exp(-gamma * _sqdist(Xtr, Xtr) / p)
    n = K.shape[0]
    ymean = y_train.mean()
    alpha = np.linalg.solve(K + lam * np.eye(n), y_train - ymean)
    Kte = np.exp(-gamma * _sqdist(Xte, Xtr) / p)
    return Kte @ alpha + ymean
