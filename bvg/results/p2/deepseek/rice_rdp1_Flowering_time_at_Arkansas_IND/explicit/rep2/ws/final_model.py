
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP (genomic BLUP) with an ensemble of ridge regularization strengths,
    for robustness across divergent populations."""
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()
    X_new = np.asarray(X_new, dtype=float)

    mu = X_train.mean(axis=0)
    Xtr_c = X_train - mu
    n, m = Xtr_c.shape
    K = (Xtr_c @ Xtr_c.T) / m
    y_mean = y_train.mean()

    Xte_c = X_new - mu
    K_cross = (Xte_c @ Xtr_c.T) / m

    preds = np.zeros(X_new.shape[0])
    lambdas = [0.3, 0.5, 1.0, 2.0, 5.0]
    for lam in lambdas:
        alpha = np.linalg.solve(K + lam * np.eye(n), y_train - y_mean)
        preds += (y_mean + K_cross @ alpha)
    return preds / len(lambdas)
