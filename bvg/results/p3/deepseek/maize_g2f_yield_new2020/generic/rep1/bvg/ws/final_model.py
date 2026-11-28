import numpy as np


def fit_predict(X_train, y_train, X_new):
    """
    GBLUP genomic prediction for additive polygenic traits.

    Parameters
    ----------
    X_train : (n, p) array of genotypes coded 0/1/2
    y_train : (n,) array of phenotypes
    X_new   : (m, p) array of genotypes to predict

    Returns
    -------
    (m,) array of predicted phenotypes
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    m = X_train.mean(axis=0)
    s = X_train.std(axis=0)
    s[s == 0] = 1.0
    Ztr = (X_train - m) / s
    Zte = (X_new - m) / s

    p = Ztr.shape[1]
    # Additive genomic relationship matrices
    K = Ztr @ Ztr.T / p
    Kte = Zte @ Ztr.T / p

    # Strong ridge regularization tuned by forward (temporal) validation.
    # New material is only weakly related to training material, so strong
    # shrinkage of predictions toward the training mean generalizes best.
    lam = 0.05
    n = K.shape[0]
    ymean = y_train.mean()
    A = K + lam * np.eye(n)
    alpha = np.linalg.solve(A, y_train - ymean)
    return ymean + Kte @ alpha
