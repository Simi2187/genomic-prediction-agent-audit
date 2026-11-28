
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train and y_train,
    then predict on X_new.

    Parameters
    ----------
    X_train : np.ndarray
        Training genotypes (n_samples, n_features)
    y_train : np.ndarray
        Training yields (n_samples,)
    X_new   : np.ndarray
        New genotypes to predict (n_new_samples, n_features)

    Returns
    -------
    predictions : np.ndarray
        Predicted yields for X_new
    """
    # Simple regularized linear model
    model = Ridge(alpha=1.0, random_state=42, max_iter=10000)
    model.fit(X_train, y_train)
    return model.predict(X_new)
