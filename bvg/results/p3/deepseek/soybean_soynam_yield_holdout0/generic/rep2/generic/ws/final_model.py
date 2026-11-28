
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

    # Two-stage model:
    # Stage 1: Ridge regression on markers to predict the (latent) family mean.
    # Stage 2: GBLUP on the residuals to capture within-family / individual effects.
    alpha = 75.0
    lam = 0.3

    ridge = Ridge(alpha=alpha).fit(Xtr, y_train)
    resid_tr = y_train - ridge.predict(Xtr)

    # GBLUP on residuals
    G = Xtr @ Xtr.T / Xtr.shape[1]
    n = G.shape[0]
    G = G + np.eye(n) * 1e-6
    a = np.linalg.solve(G + lam * np.eye(n), resid_tr)
    Gte = Xte @ Xtr.T / Xtr.shape[1]
    gblup_pred = Gte @ a

    pred = ridge.predict(Xte) + gblup_pred
    return pred
