
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts for the new data.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (phenotypes).
        X_new (numpy array): New data (genotypes) to predict for.

    Returns:
        numpy array: Predictions for the new data.
    """
    n_components = 50
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_new_pca = pca.transform(X_new)

    model = Ridge(alpha=10)
    model.fit(X_train_pca, y_train)
    y_pred = model.predict(X_new_pca)
    return y_pred
