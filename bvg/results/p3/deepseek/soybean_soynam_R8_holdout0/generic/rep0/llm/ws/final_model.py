import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Ensemble GBLUP + ridge genomic prediction, tuned for predicting new
    biparental families (new crosses) not represented in the training data.

    Parameters
    ----------
    X_train : (n_samples, n_markers) array, genotypes coded 0/1/2
    y_train : (n_samples,) array of phenotypes
    X_new   : (n_new, n_markers) array of genotypes to predict

    Returns
    -------
    (n_new,) array of predicted phenotype values.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    mu = y_train.mean()
    yc = y_train - mu
    n = X_train.shape[0]

    # Allele frequencies from training data
    freq = X_train.mean(axis=0) / 2.0
    Ztr = X_train - 2.0 * freq
    Znew = X_new - 2.0 * freq
    denom = 2.0 * np.sum(freq * (1.0 - freq))
    if denom <= 0:
        denom = 1.0

    # ---- GBLUP component (VanRaden relationship matrix) ----
    # A larger ridge (lam) is used because, for new (unrelated) families,
    # the relationship matrix is dominated by off-diagonal noise, so stronger
    # shrinkage generalizes better across families than the low-lambda value
    # that is optimal for within-population (sibling) prediction.
    G_train = (Ztr @ Ztr.T) / denom
    G_cross = (Znew @ Ztr.T) / denom
    lam = 0.3
    alpha = np.linalg.solve(G_train + lam * np.eye(n), yc)
    pred_gblup = G_cross @ alpha + mu

    # ---- Ridge component on standardized markers (dual form) ----
    Xm = X_train.mean(axis=0)
    Xs = X_train.std(axis=0)
    Xs[Xs < 1e-8] = 1e-8
    Xtr_s = (X_train - Xm) / Xs
    Xnew_s = (X_new - Xm) / Xs
    a = 300.0
    K = Xtr_s @ Xtr_s.T
    dual = np.linalg.solve(K + a * np.eye(n), yc)
    pred_ridge = (Xnew_s @ Xtr_s.T) @ dual + mu

    return 0.5 * pred_gblup + 0.5 * pred_ridge
