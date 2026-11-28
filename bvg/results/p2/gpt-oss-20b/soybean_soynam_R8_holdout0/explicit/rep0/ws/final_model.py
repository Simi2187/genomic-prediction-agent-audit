import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model with cross-validation on the training data and
    predict the phenotype for new genotypes.

    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training individuals (n_samples ¡Á n_markers).
    y_train : numpy.ndarray
        Phenotype values for training individuals.
    X_new   : numpy.ndarray
        Genotype matrix for individuals to predict.

    Returns
    -------
    numpy.ndarray
        Predicted phenotype values for X_new.
    """
    alphas = np.logspace(-3, 3, 10)
    model = RidgeCV(alphas=alphas)
    model.fit(X_train, y_train)
    return model.predict(X_new)