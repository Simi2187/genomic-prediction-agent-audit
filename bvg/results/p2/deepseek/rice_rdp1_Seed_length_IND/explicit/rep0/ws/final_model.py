
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP / RR-BLUP genomic prediction.
    X_train: (n_train, n_markers) coded 0/1/2
    y_train: (n_train,)
    X_new:   (n_new, n_markers)
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers using training means
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu

    # Genomic relationship matrix (VanRaden style, scaled)
    p = Xtr.shape[1]
    K = Xtr @ Xtr.T / p
    n = Xtr.shape[0]

    # Ridge regularization (lambda chosen via leave-subpopulation-out CV)
    lam = 0.5
    K_reg = K + lam * np.eye(n)

    y_mean = y_train.mean()
    yc = y_train - y_mean

    alpha = np.linalg.solve(K_reg, yc)
    Kte = Xte @ Xtr.T / p
    pred = y_mean + Kte @ alpha
    return pred
