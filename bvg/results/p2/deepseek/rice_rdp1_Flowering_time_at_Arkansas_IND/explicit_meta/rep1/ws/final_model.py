
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """G-BLUP genomic prediction. X are genotype matrices coded 0/1/2."""
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    # Standardize markers using training statistics
    m = X_train.mean(0)
    s = X_train.std(0)
    s[s == 0] = 1.0
    Ztr = (X_train - m) / s
    Zte = (X_new - m) / s

    p = Ztr.shape[1]
    # Genomic relationship matrix among training individuals
    G = (Ztr @ Ztr.T) / p
    n = G.shape[0]

    lam = 0.5
    mu = y_train.mean()
    alpha = np.linalg.solve(G + lam * np.eye(n), y_train - mu)

    Gte = (Zte @ Ztr.T) / p
    pred = mu + Gte @ alpha
    return pred
