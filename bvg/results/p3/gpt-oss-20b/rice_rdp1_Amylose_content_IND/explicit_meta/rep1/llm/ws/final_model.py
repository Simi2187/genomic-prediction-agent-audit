import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    """
    Train a Random Forest regressor on X_train, y_train and predict on X_new.
    
    Parameters
    ----------
    X_train : numpy.ndarray
        Training genotype matrix, shape (n_samples, n_markers).
    y_train : numpy.ndarray
        Training phenotype vector, shape (n_samples,).
    X_new   : numpy.ndarray
        Genotype matrix for new samples, shape (n_new_samples, n_markers).
    
    Returns
    -------
    preds : numpy.ndarray
        Predicted amylose content for X_new, shape (n_new_samples,).
    """
    model = RandomForestRegressor(
        n_estimators=200,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model.predict(X_new)
