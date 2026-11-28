import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction: ridge regression on the genomic relationship matrix.

    X_train, X_new: (n, m) arrays of genotypes coded 0/1/2.
    y_train: (n,) phenotype values.
    Returns predictions for X_new.

    Genotypes are centered by training allele frequencies and a genomic best
    linear unbiased predictor (ridge on the genomic relationship matrix) is
    fitted. For genetic groups far from the training data, realized relatedness
    is low and predictions shrink toward the training mean, so cross-group
    accuracy is expected to be modest.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    lam = 1.0  # ridge penalty on the genomic relationship matrix

    # Center genotypes by training allele frequencies (2p)
    p = X_train.mean(axis=0) / 2.0
    Z = X_train - 2.0 * p
    Znew = X_new - 2.0 * p
    m = Z.shape[1]

    # Genomic relationship matrices
    G = Z @ Z.T / m
    Gnew = Znew @ Z.T / m

    mu = y_train.mean()
    yc = y_train - mu

    # Solve (G + lam*I) alpha = yc
    A = G + lam * np.eye(len(y_train))
    alpha = np.linalg.solve(A, yc)

    return mu + Gnew @ alpha
