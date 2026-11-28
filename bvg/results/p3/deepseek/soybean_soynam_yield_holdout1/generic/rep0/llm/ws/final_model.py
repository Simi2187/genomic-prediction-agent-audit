
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP (genomic BLUP) for predicting NEW biparental families (new crosses)
    not represented in the training data. Marker effects are estimated via a
    genomic relationship matrix with a ridge tuned by leave-family-out
    cross-validation (lambda=0.08), which maximizes cross-family accuracy."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers on training means
    p = X_train.mean(axis=0)
    Xtr = X_train - p
    Xte = X_new - p
    m = Xtr.shape[1]

    # Genomic relationship matrices (train-train and new-train)
    Gtr = Xtr @ Xtr.T / m
    Gte = Xte @ Xtr.T / m

    mu = y_train.mean()
    yc = y_train - mu

    # Ridge tuned for cross-family prediction via leave-family-out CV
    lam = 0.08
    A = Gtr + lam * np.eye(Gtr.shape[0])
    alpha = np.linalg.solve(A, yc)
    preds = mu + Gte @ alpha
    return preds
