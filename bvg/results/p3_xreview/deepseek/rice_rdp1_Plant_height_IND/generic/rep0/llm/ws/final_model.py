import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Gaussian kernel ridge regression (KRR) genomic prediction model.

    X arrays are genotype dosage matrices (n_samples x n_markers).
    Hyperparameters (gamma=1.0, lam=2.0) were selected by
    leave-one-subpopulation-out cross-validation on the RDP1 rice dataset
    for Plant height, i.e. the scenario in which the model is applied to a
    genetic group not represented in the training data.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    gamma = 1.0
    lam = 2.0

    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu

    p = Xtr.shape[1]

    def sqdist(A, B):
        return (np.sum(A ** 2, axis=1)[:, None]
                + np.sum(B ** 2, axis=1)[None, :]
                - 2.0 * (A @ B.T))

    K = np.exp(-gamma * sqdist(Xtr, Xtr) / p)
    Kte = np.exp(-gamma * sqdist(Xte, Xtr) / p)

    y_mean = y_train.mean()
    n = K.shape[0]
    alpha = np.linalg.solve(K + lam * np.eye(n), y_train - y_mean)
    return y_mean + Kte @ alpha
