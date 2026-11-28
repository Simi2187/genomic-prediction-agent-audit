
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction using a VanRaden genomic relationship matrix.

    Uses strong ridge shrinkage (lambda=5) on the genomic relationship matrix,
    which maximizes robustness when predicting individuals from a genetic group
    not represented in the training data (cross-subpopulation generalization).
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()

    # Allele frequencies estimated from the training set only
    p = X_train.mean(axis=0) / 2.0
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0

    def grm(A, B):
        ZA = A - 2.0 * p
        ZB = B - 2.0 * p
        return (ZA @ ZB.T) / denom

    K = grm(X_train, X_train)
    K_new = grm(X_new, X_train)

    lam = 5.0
    A = K + lam * np.eye(K.shape[0])

    y_mean = y_train.mean()
    alpha = np.linalg.solve(A, y_train - y_mean)
    return np.asarray(K_new @ alpha + y_mean).ravel()
