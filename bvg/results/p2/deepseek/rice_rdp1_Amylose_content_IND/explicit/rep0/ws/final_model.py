
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """
    GBLUP genomic prediction model.
    X_train: (n, p) genotype matrix coded 0/1/2
    y_train: (n,) phenotypes
    X_new:   (m, p) genotypes to predict
    Returns (m,) predictions.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    p = Ztr.shape[1]
    G = Ztr @ Ztr.T / p          # genomic relationship matrix (train)
    Gte = Zte @ Ztr.T / p        # relatedness new-to-train

    ym = y_train.mean()
    yc = y_train - ym

    # Ridge / GBLUP solve: (G + alpha I) b = yc
    alpha = 0.3
    n = G.shape[0]
    A = G + alpha * np.eye(n)
    b = np.linalg.solve(A, yc)

    return Gte @ b + ym
