import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction: blend of GBLUP and marker Ridge regression.

    Parameters
    ----------
    X_train : (n_train, n_markers) array of genotype dosages (0/1/2-like)
    y_train : (n_train,) array of phenotype values
    X_new   : (n_new, n_markers) array of genotype dosages

    Returns
    -------
    predictions : (n_new,) numpy array
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    mu_X = X_train.mean(axis=0)
    sd_X = X_train.std(axis=0) + 1e-8
    Z = (X_train - mu_X) / sd_X
    Xn = (X_new - mu_X) / sd_X

    lam = 0.15      # GBLUP ridge penalty on the genomic relationship matrix
    alpha = 2500.0  # marker Ridge penalty
    w = 0.15        # weight on GBLUP in the blend

    # --- GBLUP (kernel ridge on genomic relationship matrix) ---
    G = Z @ Z.T / Z.shape[1]
    n = G.shape[0]
    ymean = y_train.mean()
    a = np.linalg.solve(G + lam * np.eye(n), y_train - ymean)
    g_pred = ymean + (Xn @ Z.T / Z.shape[1]) @ a

    # --- Marker Ridge regression ---
    m = Ridge(alpha=alpha)
    m.fit(Z, y_train)
    r_pred = m.predict(Xn)

    return w * g_pred + (1.0 - w) * r_pred
