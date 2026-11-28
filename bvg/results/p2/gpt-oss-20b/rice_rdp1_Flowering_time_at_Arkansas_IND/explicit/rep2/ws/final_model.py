import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on X_train, y_train and return predictions for X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray, shape (n_samples, n_features)
        Genotype matrix for training individuals.
    y_train : numpy.ndarray, shape (n_samples,)
        Phenotype vector (Flowering time at Arkansas) for training individuals.
    X_new   : numpy.ndarray, shape (n_new_samples, n_features)
        Genotype matrix for new individuals to predict.
    
    Returns
    -------
    predictions : numpy.ndarray, shape (n_new_samples,)
        Predicted Flowering time at Arkansas.
    """
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 13)))
    ])
    pipe.fit(X_train, y_train)
    return pipe.predict(X_new)
