
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of Amylose content.

    Uses ridge regression (L2-regularized multi-locus BLUP-style model) on
    mean-centered SNP genotypes. Heavy regularization is essential for
    generalization to genetic groups not represented in training.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    # Center markers using training means (keeps intercept meaningful)
    mu = X_train.mean(axis=0, keepdims=True)
    Xtr = X_train - mu
    Xte = X_new - mu

    model = Ridge(alpha=30000.0, fit_intercept=True)
    model.fit(Xtr, y_train)
    return model.predict(Xte).ravel()
