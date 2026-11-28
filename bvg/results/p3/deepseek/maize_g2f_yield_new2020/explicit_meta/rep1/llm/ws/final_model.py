
import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP (kernel ridge on the genomic relationship
    matrix G = X X^T / p).

    Parameters
    ----------
    X_train : (n_train, p) array of 0/1/2 coded genotypes
    y_train : (n_train,) array of phenotypes
    X_new   : (n_new, p) array of 0/1/2 coded genotypes

    Returns
    -------
    (n_new,) array of predicted phenotype values.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    # Centre markers on the training means.
    mu = X_train.mean(axis=0)
    A = X_train - mu
    B = X_new - mu

    p = A.shape[1]

    # Genomic relationship matrix among training individuals.
    G = A @ A.T / p

    # Ridge coefficient (shrinkage) tuned by leave-one-year-out CV on this
    # dataset (the scheme that matches the target task of predicting new
    # hybrids in an unseen year); the optimum is broad over 0.1-0.5.
    alpha = 0.2
    n = G.shape[0]
    a = np.linalg.solve(G + alpha * np.eye(n), y_train)

    # Relationships between new individuals and training individuals.
    G_new = B @ A.T / p

    return G_new @ a
