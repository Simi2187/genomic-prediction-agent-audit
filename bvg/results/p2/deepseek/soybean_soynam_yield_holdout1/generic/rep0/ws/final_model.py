
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP (genomic best linear unbiased prediction) with a small ridge.
    Predicts centered yield; new material assumed from related/same families
    as training data (within-family prediction scenario)."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers using training means
    p = X_train.mean(axis=0)
    Xtr = X_train - p
    Xte = X_new - p
    m = Xtr.shape[1]

    # Genomic relationship matrices
    Gtr = Xtr @ Xtr.T / m
    Gte = Xte @ Xtr.T / m

    mu = y_train.mean()
    yc = y_train - mu

    # Small ridge (tuned via within-family cross-validation)
    lam = 0.02
    A = Gtr + lam * np.eye(Gtr.shape[0])
    alpha = np.linalg.solve(A, yc)
    preds = mu + Gte @ alpha
    return preds
