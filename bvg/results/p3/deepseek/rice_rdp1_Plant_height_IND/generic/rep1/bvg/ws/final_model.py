import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of plant height via GBLUP (genomic relationship matrix).

    Intended for predicting accessions from a genetic group not represented in the
    training data (cross-population transfer). Genotypes are standardized per marker
    using training statistics, a genomic relationship matrix G = ZZ^T / p is formed,
    and a ridge-penalized BLUP is solved. The penalty lambda=0.5 was selected by
    leave-one-subpopulation-out cross-validation on the RDP1 dataset.

    Parameters
    ----------
    X_train : np.ndarray (n_train, n_markers)  SNP genotypes (0/1/2-coded, imputed)
    y_train : np.ndarray (n_train,)            phenotype values
    X_new   : np.ndarray (n_new, n_markers)    genotypes to predict

    Returns
    -------
    np.ndarray of predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0) + 1e-9
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    p = Ztr.shape[1]
    G = Ztr @ Ztr.T / p
    n = G.shape[0]

    lam = 0.5
    A = G + lam * np.eye(n)
    y_mean = y_train.mean()
    alpha = np.linalg.solve(A, y_train - y_mean)

    Gte = Zte @ Ztr.T / p
    return Gte @ alpha + y_mean
