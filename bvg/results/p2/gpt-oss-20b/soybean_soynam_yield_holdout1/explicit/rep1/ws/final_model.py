import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.

    Parameters
    ----------
    X_train : numpy.ndarray of shape (n_samples, n_features)
        Genotype matrix for training samples.
    y_train : numpy.ndarray of shape (n_samples,)
        Yield values for training samples.
    X_new   : numpy.ndarray of shape (n_new_samples, n_features)
        Genotype matrix for new samples to predict.

    Returns
    -------
    y_pred : numpy.ndarray of shape (n_new_samples,)
        Predicted yield values for X_new.
    """
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_std = scaler.fit_transform(X_train)
    X_new_std = scaler.transform(X_new)

    model = Ridge(alpha=1.0, random_state=0, max_iter=10000)
    model.fit(X_train_std, y_train)
    return model.predict(X_new_std)