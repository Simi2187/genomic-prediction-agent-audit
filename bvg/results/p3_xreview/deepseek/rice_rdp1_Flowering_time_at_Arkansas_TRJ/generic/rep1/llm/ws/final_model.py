import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction for flowering time, intended to transfer to new
    subpopulations (leave-one-subpopulation-out setting).

    Model: GBLUP - ridge regression on the genomic relationship matrix (kernel
    ridge), using standardized SNP dosages. This was the most robust predictor
    under leave-one-subpopulation-out cross-validation.

    Parameters
    ----------
    X_train : (n_train, n_markers) array of genotype dosages
    y_train : (n_train,) phenotype values
    X_new   : (n_new, n_markers) array of genotype dosages

    Returns
    -------
    predictions : (n_new,) numpy array
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    mu_X = X_train.mean(axis=0)
    sd_X = X_train.std(axis=0) + 1e-8
    Z = (X_train - mu_X) / sd_X
    Xn = (X_new - mu_X) / sd_X

    lam = 1.0  # ridge penalty on the genomic relationship matrix

    # Genomic relationship matrix (training x training)
    G = Z @ Z.T / Z.shape[1]
    n = G.shape[0]
    ymean = y_train.mean()

    # Solve (G + lam I) alpha = y - mean(y)
    alpha = np.linalg.solve(G + lam * np.eye(n), y_train - ymean)

    # Predict: G_new,train @ alpha + mean
    G_new = Xn @ Z.T / Z.shape[1]
    return ymean + G_new @ alpha
