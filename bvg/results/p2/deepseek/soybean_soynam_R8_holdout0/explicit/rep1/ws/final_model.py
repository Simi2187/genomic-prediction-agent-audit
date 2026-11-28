import numpy as np

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of R8 (days-to-maturity line effect) for new biparental families.

    Linear kernel ridge regression (GBLUP with an additive/linear kernel) on centered
    0/1/2 SNP genotypes. The L2 penalty (alpha=500) was tuned by cross-family
    cross-validation so that additive marker effects generalize to individuals from
    families not represented in the training data.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers using training statistics only (no leakage)
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu

    # Center phenotype
    ym = y_train.mean()
    yc = y_train - ym

    n = Xtr.shape[0]
    alpha = 500.0
    # Linear kernel ridge: (X X^T + alpha I) a = yc ; pred = X_new X^T a + ym
    K = Xtr @ Xtr.T
    a = np.linalg.solve(K + alpha * np.eye(n), yc)
    return (Xte @ Xtr.T) @ a + ym
