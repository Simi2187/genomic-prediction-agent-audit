import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction for grain yield (line effect).

    Standardizes SNP markers using training statistics, builds the marker-based
    genomic relationship matrix from the training individuals, fits a GBLUP
    mixed model by solving (K + alpha*I) beta = y_centered, and predicts the new
    individuals via their genomic relationship to the training set.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    # Standardize markers with training statistics
    m = X_train.mean(axis=0)
    s = X_train.std(axis=0)
    s[s == 0] = 1.0
    Xtr = (X_train - m) / s
    Xte = (X_new - m) / s

    p = Xtr.shape[1]
    # Genomic relationship matrices (mean-centred, scaled by number of markers)
    K = Xtr @ Xtr.T / p
    Kte = Xte @ Xtr.T / p

    n = K.shape[0]
    yc = y_train - y_train.mean()
    alpha = 0.15  # ridge penalty tuned by family-based cross-validation
    beta = np.linalg.solve(K + alpha * np.eye(n), yc)
    pred = Kte @ beta + y_train.mean()
    return pred
