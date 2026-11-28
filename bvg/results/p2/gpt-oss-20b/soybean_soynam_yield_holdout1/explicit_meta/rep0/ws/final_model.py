
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on the full training data and predict
    for new genotypes.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix of training lines.
    y_train : np.ndarray, shape (n_samples,)
        Yield values for training lines.
    X_new   : np.ndarray, shape (n_new, n_features)
        Genotype matrix of new lines.

    Returns
    -------
    predictions : np.ndarray, shape (n_new,)
        Predicted yields for the new lines.
    """
    model = Ridge(alpha=1.0, random_state=0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
