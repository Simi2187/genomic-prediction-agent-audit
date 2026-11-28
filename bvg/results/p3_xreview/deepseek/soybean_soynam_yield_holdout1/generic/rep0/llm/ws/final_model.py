
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP (genomic BLUP) for predicting lines from NEW biparental families
    (new crosses) not represented in the training data.

    Ridge penalty lambda=0.1 was selected by leave-one-family-out cross-validation
    (the scenario of predicting unseen crosses). Smaller/larger penalties were
    worse under this scheme. Predictions are centered on the training mean.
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

    # Ridge penalty tuned via leave-family-out CV for cross-family prediction
    lam = 0.1
    A = Gtr + lam * np.eye(Gtr.shape[0])
    alpha = np.linalg.solve(A, yc)
    return mu + Gte @ alpha
