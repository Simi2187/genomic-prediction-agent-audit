
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP (genomic best linear unbiased prediction) via kernel ridge regression
    on the VanRaden genomic relationship matrix. Trains a new model on each call.
    Ridge penalty lambda=0.1 chosen to maximise leave-one-subpopulation-out
    (cross-population) prediction accuracy."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    lam = 0.1

    mu = X_train.mean(axis=0)
    Xtr_c = X_train - mu
    Xte_c = X_new - mu

    p = X_train.mean(axis=0) / 2.0
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0
    K = (Xtr_c @ Xtr_c.T) / denom
    Kt = (Xte_c @ Xtr_c.T) / denom

    ym = y_train.mean()
    n = len(y_train)
    A = K + lam * np.eye(n)
    alpha = np.linalg.solve(A, y_train - ym)
    return Kt @ alpha + ym
