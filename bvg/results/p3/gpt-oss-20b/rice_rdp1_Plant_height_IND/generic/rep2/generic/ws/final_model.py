
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on X_train, y_train and predict on X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
        Genotype matrix for training individuals.
    y_train : numpy.ndarray, shape (n_samples,)
        Plant height phenotypes for training individuals.
    X_new   : numpy.ndarray, shape (m_samples, n_features)
        Genotype matrix for new individuals to predict.
    
    Returns
    -------
    preds : numpy.ndarray, shape (m_samples,)
        Predicted plant height for the new individuals.
    """
    model = RidgeCV(alphas=np.logspace(-6, 6, 13))
    model.fit(X_train, y_train)
    return model.predict(X_new)
