import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP / ridge regression on centered marker matrix (dual form).
    X_*: (n, m) genotype arrays coded 0/1/2.
    Returns predicted yield for X_new.

    Ridge penalty lambda=0.05 was selected in the stringent
    relatedness-stratified (20-cluster) cross-validation regime that
    mimics prediction of genuinely novel material.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    mu = X_train.mean(axis=0)
    Gtr = X_train - mu
    Gte = X_new - mu

    m = Gtr.shape[1]
    n = Gtr.shape[0]
    lam = 0.05

    K = Gtr @ Gtr.T / m
    K += np.eye(n) * lam
    yc = y_train - y_train.mean()
    alpha = np.linalg.solve(K, yc)
    pred = (Gte @ Gtr.T / m) @ alpha + y_train.mean()
    return pred
