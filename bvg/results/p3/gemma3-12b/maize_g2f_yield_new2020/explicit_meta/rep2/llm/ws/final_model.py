
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    """
    Trains a RandomForestRegressor model on the training data and makes predictions
    for the new data.

    Args:
        X_train (numpy.ndarray): Training data features.
        y_train (numpy.ndarray): Training data target values.
        X_new (numpy.ndarray): New data features to predict.

    Returns:
        numpy.ndarray: Predictions for the new data.
    """
    # Feature selection: select top 2000 SNPs based on variance
    variance = np.var(X_train, axis=0)
    top_snps = np.argsort(variance)[::-1][:2000]
    X_train_selected = X_train[:, top_snps]
    X_new_selected = X_new[:, top_snps]

    model = RandomForestRegressor(random_state=42, n_jobs=-1,
                               n_estimators=100, max_depth=5)
    model.fit(X_train_selected, y_train)
    return model.predict(X_new_selected)
