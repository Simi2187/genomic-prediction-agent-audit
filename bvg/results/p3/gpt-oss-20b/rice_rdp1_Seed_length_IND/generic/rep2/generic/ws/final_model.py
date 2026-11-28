
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge regression model on X_train, y_train and return predictions for X_new.
    
    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_features)
        Genotype matrix for training.
    y_train : np.ndarray, shape (n_samples,)
        Seed length values for training.
    X_new   : np.ndarray, shape (n_new_samples, n_features)
        Genotype matrix for which predictions are required.
    
    Returns
    -------
    preds : np.ndarray, shape (n_new_samples,)
        Predicted seed length values.
    """
    pipeline = make_pipeline(
        StandardScaler(with_mean=False),  # SNP data is sparse; do not center
        RidgeCV(alphas=np.logspace(-3, 3, 13), cv=5, random_state=42)
    )
    pipeline.fit(X_train, y_train)
    return pipeline.predict(X_new)
