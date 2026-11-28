import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction (GBLUP / kernel ridge regression on VanRaden GRM).

    Parameters
    ----------
    X_train : (n_train, m) array of genotypes coded 0/1/2
    y_train : (n_train,) array of phenotypes
    X_new   : (n_new, m) array of genotypes coded 0/1/2

    Returns
    -------
    predictions : (n_new,) numpy array
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    # Allele frequencies estimated from the training set only.
    p = X_train.mean(axis=0) / 2.0
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        return np.full(X_new.shape[0], y_train.mean())

    # Centered marker matrices (VanRaden method 1).
    Ztr = X_train - 2.0 * p
    Znew = X_new - 2.0 * p

    # Genomic relationship matrices.
    Gtr = (Ztr @ Ztr.T) / denom            # n_train x n_train
    Gnew = (Znew @ Ztr.T) / denom          # n_new   x n_train

    # GBLUP solved as kernel ridge regression with ridge penalty lambda,
    # selected by leave-one-family-out (biparental family) cross-validation.
    lam = 0.15
    n = Gtr.shape[0]
    A = Gtr + lam * np.eye(n)
    mu = y_train.mean()
    alpha = np.linalg.solve(A, y_train - mu)

    return mu + Gnew @ alpha
