import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction for plant height via ridge regression on centered SNP markers
    (equivalent to GBLUP with an additive genomic relationship matrix).

    Designed for predicting lines from NEW biparental families (new crosses) not seen in
    training. A single additive marker model with strong L2 regularization is used: with
    ~130 lines per family and thousands of markers, strong shrinkage is essential, and the
    additive marker model captures the within-family genetic signal that transfers across
    unrelated crosses. Markers are centered using training means only (no leakage).
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xne = X_new - mu

    # Scale penalty with number of markers for stability across datasets.
    alpha = 1500.0 * (X_train.shape[1] / 4312.0)
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(Xtr, y_train)
    return model.predict(Xne)
