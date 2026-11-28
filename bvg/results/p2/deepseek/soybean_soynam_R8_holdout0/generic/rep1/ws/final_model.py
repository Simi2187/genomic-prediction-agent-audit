import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction.

    X_train: (n, m) genotype dosage matrix (0/1/2, imputed)
    y_train: (n,) phenotype vector
    X_new:   (k, m) genotype dosage matrix for new individuals
    Returns (k,) predictions.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    # Center markers using training allele frequencies
    mu_g = X_train.mean(axis=0)
    Ztr = X_train - mu_g
    Znew = X_new - mu_g

    # VanRaden-style scaling
    p = mu_g / 2.0
    denom = 2.0 * np.mean(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0

    # Genomic relationship matrix (train x train) and (new x train)
    K = (Ztr @ Ztr.T) / denom
    Knew = (Znew @ Ztr.T) / denom

    # Normalize so mean diagonal is 1 (stabilizes lambda scale)
    scale = np.mean(np.diag(K))
    if scale > 0:
        K = K / scale
        Knew = Knew / scale

    lam = 0.03  # tuned via cross-validation
    n = len(y_train)
    mu_y = y_train.mean()
    A = K + lam * np.eye(n)
    alpha = np.linalg.solve(A, y_train - mu_y)
    return Knew @ alpha + mu_y
