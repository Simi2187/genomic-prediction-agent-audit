import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of plant height (ridge regression on SNP markers).

    Hyperparameters (L2 penalty alpha=30000) were selected under a
    leave-one-subpopulation-out cross-validation scheme on the RDP1 dataset,
    which is the appropriate evaluation when the target material belongs to a
    genetic group not represented in the training data.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_train, n_markers)  genotype matrix (imputed, 0/1/2-coded)
    y_train : np.ndarray, shape (n_train,)            phenotype values
    X_new   : np.ndarray, shape (n_new, n_markers)    genotypes to predict

    Returns
    -------
    np.ndarray of predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    # Center markers using training statistics.
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu

    y_mean = y_train.mean()
    model = Ridge(alpha=30000.0)
    model.fit(Xtr, y_train - y_mean)

    return model.predict(Xte) + y_mean
