
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and predict on X_new.
    
    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Training genotype matrix.
    y_train : np.ndarray, shape (n_samples,)
        Training phenotype vector (Amylose content).
    X_new   : np.ndarray, shape (n_new_samples, n_features)
        Genotype matrix for which predictions are required.
        
    Returns
    -------
    preds : np.ndarray, shape (n_new_samples,)
        Predicted Amylose content for X_new.
    """
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    ridge = RidgeCV(alphas=np.logspace(-3, 3, 13))
    ridge.fit(X_train_scaled, y_train)

    preds = ridge.predict(X_new_scaled)
    return preds
