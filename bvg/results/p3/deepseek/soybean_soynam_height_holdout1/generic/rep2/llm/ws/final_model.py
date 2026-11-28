import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction for soybean plant height.

    Intended use: predicting lines from NEW biparental families (new crosses)
    that are absent from the training set. The shrinkage parameter was selected
    by leave-one-family-out cross-validation, the scheme matching this use case.

    Parameters
    ----------
    X_train : (n, p) array, genotypes coded 0/1/2
    y_train : (n,) array, phenotypes
    X_new   : (m, p) array, genotypes of individuals to predict

    Returns
    -------
    (m,) array of predicted phenotypes.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0.0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    p = Ztr.shape[1]
    K = Ztr @ Ztr.T / p

    ymean = y_train.mean()
    yc = y_train - ymean

    # Ridge / GBLUP shrinkage, tuned by leave-one-family-out CV.
    lam = 0.5
    n = K.shape[0]
    alpha = np.linalg.solve(K + lam * np.eye(n), yc)

    Kte = Zte @ Ztr.T / p
    return ymean + Kte @ alpha
