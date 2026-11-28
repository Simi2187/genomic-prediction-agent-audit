
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction.

    Fits a genomic best linear unbiased predictor using a VanRaden-style
    genomic relationship matrix built from centered, allele-frequency-scaled
    marker genotypes. Works well across divergent subpopulations because it
    models genome-wide relatedness rather than individual marker effects.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Allele frequencies from training data (markers coded 0/1/2)
    af = X_train.mean(axis=0) / 2.0
    denom = 2.0 * np.sum(af * (1.0 - af))
    if denom <= 0:
        denom = 1.0

    Ztr = X_train - 2.0 * af          # centered genotypes
    Znew = X_new - 2.0 * af

    # Genomic relationship matrix among training individuals
    G = Ztr @ Ztr.T / denom
    n = len(y_train)

    # Ridge-like regularization (lambda relative to G scale)
    lam = 0.1
    K = G + lam * np.eye(n)

    ybar = y_train.mean()
    alpha = np.linalg.solve(K, y_train - ybar)

    # Cross-relationship between test and training individuals
    G_new = Znew @ Ztr.T / denom
    return ybar + G_new @ alpha
