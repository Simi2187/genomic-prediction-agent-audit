import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP (ridge regression on the genomic relationship matrix).

    Intended for predicting new plant material that may come from a genetic group
    (subpopulation) not represented in the training set. Regularization is tuned for
    cross-population generalization (leave-one-subpopulation-out), which requires
    weaker shrinkage than within-population prediction.

    Parameters
    ----------
    X_train : (n_train, n_markers) genotype matrix, coded 0/1/2.
    y_train : (n_train,) phenotype vector.
    X_new   : (n_new, n_markers) genotype matrix for new material.

    Returns
    -------
    numpy array of predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using TRAIN statistics only (avoid leakage)
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    n, p = Ztr.shape
    y_mean = y_train.mean()
    yc = y_train - y_mean

    # Genomic relationship matrix (linear kernel) and GBLUP dual solution
    G = (Ztr @ Ztr.T) / p
    lam = 0.1  # tuned by leave-one-subpopulation-out cross-validation
    alpha = np.linalg.solve(G + lam * np.eye(n), yc)

    # Cross-covariance between test and train individuals
    Gte = (Zte @ Ztr.T) / p
    pred = y_mean + Gte @ alpha
    return pred
