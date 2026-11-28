import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model with cross‑validated alpha on the provided
    training data and predict Amylose content for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray
        Genotype matrix for training (samples x markers).
    y_train : numpy.ndarray
        Amylose content values for training samples.
    X_new : numpy.ndarray
        Genotype matrix for new samples to predict.

    Returns
    -------
    numpy.ndarray
        Predicted Amylose content for X_new.
    """
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 7), cv=5,
                    scoring="neg_mean_squared_error")
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)