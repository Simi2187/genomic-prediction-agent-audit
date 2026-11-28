
import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction model for predicting lines from new families.

    Fits a genomic best linear unbiased predictor (GBLUP) using a genomic
    relationship matrix built from centered SNP genotypes, and predicts the
    genetic values of new individuals.

    The ridge penalty (lambda=0.08) was tuned by family-held-out
    cross-validation, matching the intended use case of predicting lines from
    new biparental families (new crosses) not represented in the training set.

    Parameters
    ----------
    X_train : array-like, shape (n_train, n_markers)
        SNP genotypes coded 0/1/2 for the training individuals.
    y_train : array-like, shape (n_train,)
        Observed trait values for the training individuals.
    X_new : array-like, shape (n_new, n_markers)
        SNP genotypes for individuals to predict.

    Returns
    -------
    numpy.ndarray, shape (n_new,)
        Predicted trait values for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    n = len(y_train)
    p = X_train.shape[1]

    # Center genotypes using training means (marker allele coding)
    mu = X_train.mean(axis=0)
    Ztr = X_train - mu
    Zte = X_new - mu

    # Genomic relationship matrix (VanRaden method 1), scaled by 2*p
    G = (Ztr @ Ztr.T) / (2.0 * p)

    # GBLUP: solve (G + lambda*I) alpha = y - mean(y)
    lam = 0.08
    yc = y_train - y_train.mean()
    A = G + lam * np.eye(n)
    alpha = np.linalg.solve(A, yc)

    # Predict new individuals
    Gte = (Zte @ Ztr.T) / (2.0 * p)
    return Gte @ alpha + y_train.mean()
