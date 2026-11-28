
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on X_train, y_train and predict on X_new.

    Parameters:
    -----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix for training.
    y_train : np.ndarray, shape (n_samples,)
        Phenotype vector for training.
    X_new   : np.ndarray, shape (n_new_samples, n_features)
        Genotype matrix for prediction.

    Returns:
    --------
    y_pred : np.ndarray, shape (n_new_samples,)
        Predicted Flowering time at Arkansas.
    """
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_new_std = scaler.transform(X_new)
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train_std, y_train)
    return model.predict(X_new_std)
