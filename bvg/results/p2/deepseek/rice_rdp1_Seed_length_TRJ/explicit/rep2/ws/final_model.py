import numpy as np
from scipy.linalg import cho_factor, cho_solve


def fit_predict(X_train, y_train, X_new):
    """GBLUP (genomic best linear unbiased prediction) for genomic prediction.

    Builds a VanRaden genomic relationship matrix from the training genotypes,
    fits a ridge/mixed-model solution, and predicts the test individuals via
    their genomic relationship to the training set. This is robust to
    population structure, which matters when predicting a novel genetic group.

    Parameters
    ----------
    X_train : (n_train, m) array of genotypes coded 0/1/2
    y_train : (n_train,) array of phenotypes
    X_new   : (n_new, m) array of genotypes coded 0/1/2

    Returns
    -------
    preds : (n_new,) array of predicted phenotypes
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Allele frequencies from training set
    p = X_train.mean(axis=0) / 2.0
    # Guard against monomorphic markers
    p = np.clip(p, 1e-6, 1 - 1e-6)

    # Centered genotype matrix Z = X - 2p
    Z = X_train - 2.0 * p
    Zt = X_new - 2.0 * p

    # VanRaden scaling: 2 * sum(p(1-p))
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0

    # Genomic relationship matrices
    G = (Z @ Z.T) / denom            # (n_train, n_train)
    G_te = (Zt @ Z.T) / denom        # (n_new, n_train)

    n = G.shape[0]
    ymean = y_train.mean()
    yc = y_train - ymean

    # Mixed model / ridge penalty lambda (ratio of residual to genetic variance).
    # 0.5 was selected by leave-one-subpopulation-out validation.
    lam = 0.5

    # Solve (G + lam*I) alpha = y_centered
    A = G + lam * np.eye(n)
    try:
        c = cho_factor(A, lower=True, check_finite=False)
        alpha = cho_solve(c, yc, check_finite=False)
    except Exception:
        alpha = np.linalg.solve(A, yc)

    preds = G_te @ alpha + ymean
    return preds
