
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """
    GBLUP genomic prediction model for plant height.

    X_train : (n_train, n_markers) array coded 0/1/2
    y_train : (n_train,) phenotype array
    X_new   : (n_new, n_markers) array coded 0/1/2
    Returns  : (n_new,) predicted height

    Allele frequencies and centering are estimated from X_train only (no leakage).
    The ridge penalty was tuned by leave-one-family-out cross-validation on the
    SoyNAM data, favouring the regime that generalizes to new biparental families.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Allele frequencies and centering from training data only
    mu = X_train.mean(axis=0)
    p = mu / 2.0
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0

    Ztr = X_train - mu
    Zte = X_new - mu

    G_tr = (Ztr @ Ztr.T) / denom
    G_te = (Zte @ Ztr.T) / denom

    # Penalty chosen for generalization to new families (LOFO-tuned)
    lam = 0.5

    n = G_tr.shape[0]
    ybar = y_train.mean()
    A = G_tr + lam * np.eye(n)
    alpha = np.linalg.solve(A, y_train - ybar)
    return G_te @ alpha + ybar
