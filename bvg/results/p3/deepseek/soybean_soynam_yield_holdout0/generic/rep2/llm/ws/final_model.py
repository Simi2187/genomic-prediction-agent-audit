
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    # Two-stage genomic prediction model for yield:
    #  Stage 1: Ridge regression on standardized markers -> captures the
    #           between-family / between-cross component.
    #  Stage 2: GBLUP on the Ridge residuals -> captures within-family
    #           (individual line) genetic effects.
    alpha = 300.0
    lam = 0.3

    ridge = Ridge(alpha=alpha).fit(Xtr, y_train)
    resid_tr = y_train - ridge.predict(Xtr)

    m = Xtr.shape[1]
    K = Xtr @ Xtr.T / m
    n = K.shape[0]
    K[np.diag_indices(n)] += lam
    a = np.linalg.solve(K, resid_tr)
    gblup_pred = (Xte @ Xtr.T / m) @ a

    return ridge.predict(Xte) + gblup_pred
