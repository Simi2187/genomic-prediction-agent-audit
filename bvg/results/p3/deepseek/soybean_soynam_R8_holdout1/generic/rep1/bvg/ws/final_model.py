
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction: genomic relationship matrix (VanRaden) + ridge.
    Tuned for predicting lines from new biparental families (leave-family-out CV)."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Allele frequencies from training set
    p = X_train.mean(axis=0) / 2.0
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0
    Ztr = X_train - 2.0 * p
    Zte = X_new - 2.0 * p
    K_tr = (Ztr @ Ztr.T) / denom
    K_te = (Zte @ Ztr.T) / denom

    lam = 0.3
    mu = y_train.mean()
    A = K_tr + lam * np.eye(K_tr.shape[0])
    alpha = np.linalg.solve(A, y_train - mu)
    return K_te @ alpha + mu
