
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Genomic prediction for a new (unseen) genetic group.
    Uses a strongly-regularized ridge regression on mean-centered markers.
    Strong regularization is chosen because cross-population prediction is
    dominated by many small, widely-shared marker effects; heavy shrinkage
    is more robust than fitting population-specific effects that will not
    transfer to a different genetic group.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers using training means (no leakage from X_new)
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu

    # Standardize y
    ym = y_train.mean()
    yc = y_train - ym

    # Strong L2 regularization -> robust across populations
    # alpha scaled by number of samples to be stable across dataset sizes
    alpha = 30000.0 * (len(y_train) / 293.0)
    model = Ridge(alpha=alpha)
    model.fit(Xtr, yc)
    preds = model.predict(Xte) + ym
    return preds
