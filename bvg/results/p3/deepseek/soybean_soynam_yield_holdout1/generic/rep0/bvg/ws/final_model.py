
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP (genomic BLUP) tuned for predicting lines from NEW biparental
    families (crosses not represented in the training data).

    A small ridge (lambda=0.1) on the genomic relationship matrix was selected
    by leave-family-out cross-validation, which is the scenario of interest
    (new crosses). Larger regularization over-shrinks and hurts cross-family
    prediction, so we keep the ridge small.
    """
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

    lam = 0.1
    A = Gtr + lam * np.eye(Gtr.shape[0])
    alpha = np.linalg.solve(A, yc)
    preds = mu + Gte @ alpha
    return preds
