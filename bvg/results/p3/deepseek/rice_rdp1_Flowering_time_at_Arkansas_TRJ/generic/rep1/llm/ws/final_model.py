import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction for flowering time at Arkansas.

    Blend of GBLUP (kernel ridge on the genomic relationship matrix) and
    marker Ridge regression. Hyperparameters were selected under a
    leave-one-subpopulation-out validation regime to reflect the intended
    use of predicting a genetic group not represented in training.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu_X = X_train.mean(axis=0)
    sd_X = X_train.std(axis=0) + 1e-8
    Z = (X_train - mu_X) / sd_X
    Xn = (X_new - mu_X) / sd_X

    lam = 1.0
    alpha = 500.0
    w = 0.5

    # GBLUP
    G = Z @ Z.T / Z.shape[1]
    n = G.shape[0]
    ymean = y_train.mean()
    a = np.linalg.solve(G + lam * np.eye(n), y_train - ymean)
    g_pred = ymean + (Xn @ Z.T / Z.shape[1]) @ a

    # Marker Ridge
    m = Ridge(alpha=alpha)
    m.fit(Z, y_train)
    r_pred = m.predict(Xn)

    return w * g_pred + (1.0 - w) * r_pred
