
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP (genomic best linear unbiased prediction) for genomic prediction.

    Markers are standardized, an additive genomic relationship matrix is built
    from the training individuals, and the resulting mixed model is solved
    directly. Predictions for new individuals use the marker-based relationship
    between new and training individuals. This additive, marker-based model is
    designed to transfer to new biparental families (new crosses).
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    p = Ztr.shape[1]
    n = Ztr.shape[0]

    # Additive genomic relationship matrix (VanRaden-style, scaled)
    G = (Ztr @ Ztr.T) / p

    # GBLUP: (G + lambda*I) alpha = y - mean(y)
    lam = 0.2
    y_mean = y_train.mean()
    A = G + lam * np.eye(n)
    alpha = np.linalg.solve(A, y_train - y_mean)

    # Relationship between new and training individuals
    G_te = (Zte @ Ztr.T) / p
    return G_te @ alpha + y_mean
