
import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction.

    Builds a VanRaden-style genomic relationship matrix (GRM) from the training
    genotypes and solves a ridge-regularized mixed model. A fixed, relatively
    strong shrinkage is used because the intended application is prediction of a
    genetic group not represented in the training data, where heavy regularization
    extrapolates more safely than in-sample-tuned light shrinkage.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0)
    Ztr = X_train - mu
    Zte = X_new - mu

    # Genomic relationship matrix, scaled by number of markers
    G = Ztr @ Ztr.T / Ztr.shape[1]
    n = G.shape[0]

    # Fixed strong shrinkage for robust cross-population extrapolation.
    lam = 5.0
    K = G + lam * np.eye(n)
    alpha = np.linalg.solve(K, y_train - y_train.mean())
    Gte = Zte @ Ztr.T / Ztr.shape[1]
    return y_train.mean() + Gte @ alpha
