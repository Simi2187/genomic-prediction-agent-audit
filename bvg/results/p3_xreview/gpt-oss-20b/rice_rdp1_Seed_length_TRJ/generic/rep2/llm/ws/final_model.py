
import numpy as np
from sklearn.linear_model import ElasticNet

def fit_predict(X_train, y_train, X_new):
    """
    Train an ElasticNet model on all training data and predict phenotypes for X_new.
    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training individuals (n_samples, n_features).
    y_train : numpy.ndarray
        Phenotype values for training individuals (n_samples,).
    X_new : numpy.ndarray
        Genotype matrix for new individuals to predict (n_new, n_features).

    Returns
    -------
    numpy.ndarray
        Predicted phenotypes for X_new.
    """
    model = ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
