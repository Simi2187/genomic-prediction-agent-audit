import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)

    # Keep polymorphic markers (based on training data)
    keep = X_train.var(axis=0) > 0
    Xtr = X_train[:, keep]
    Xn = X_new[:, keep]

    # Centered genomic relationship matrix (GBLUP / rrBLUP)
    p = Xtr.mean(axis=0) / 2.0
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0
    Xtr_c = Xtr - 2.0 * p
    Xn_c = Xn - 2.0 * p

    K = Xtr_c @ Xtr_c.T / denom
    Kc = Xn_c @ Xtr_c.T / denom

    n = K.shape[0]
    mu = float(y_train.mean())
    lam = 10.0
    alpha = np.linalg.solve(K + lam * np.eye(n), y_train - mu)
    return mu + Kc @ alpha
