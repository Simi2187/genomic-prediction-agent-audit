
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    """
    Fits an ElasticNet model with PCA to the training data and predicts Amylose content for new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Amylose content values for the training set.
        X_new (numpy array): Genotype data for the new data to be predicted.

    Returns:
        numpy array: Predicted Amylose content values for the new data.
    """
    n_components = 50
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_new_pca = pca.transform(X_new)

    model = ElasticNet()
    model.fit(X_train_pca, y_train)
    y_pred = model.predict(X_new_pca)
    return y_pred
