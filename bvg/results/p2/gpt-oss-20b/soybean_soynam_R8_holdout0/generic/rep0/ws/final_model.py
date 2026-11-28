import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotypes matrix.
    y_train : numpy.ndarray
        Training phenotypes vector.
    X_new : numpy.ndarray
        New genotypes matrix to predict.
    Returns
    -------
    numpy.ndarray
        Predicted phenotypes for X_new.
    """
    model = RidgeCV(
        alphas=np.logspace(-3, 3, 50),
        cv=5,
        scoring="neg_mean_squared_error",
    )
    model.fit(X_train, y_train)
    return model.predict(X_new)