import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotypes, shape (n_samples, n_features).
    y_train : numpy.ndarray
        Training phenotypes (height), shape (n_samples,).
    X_new   : numpy.ndarray
        New genotypes to predict, shape (n_new, n_features).
    
    Returns
    -------
    preds : numpy.ndarray
        Predicted heights for X_new, shape (n_new,).
    """
    # Use the same hyperparameter search as in the accuracy estimation
    model = RidgeCV(alphas=np.logspace(-3, 3, 7), cv=3)
    model.fit(X_train, y_train)
    return model.predict(X_new)