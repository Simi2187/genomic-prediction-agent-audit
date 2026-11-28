import numpy as np
from sklearn.linear_model import ElasticNet

def fit_predict(X_train, y_train, X_new):
    """
    Fits an ElasticNet regression model and predicts seed length for new samples.

    Args:
        X_train (numpy array): Genotype data for training samples.
        y_train (numpy array): Seed length values for training samples.
        X_new (numpy array): Genotype data for new samples.

    Returns:
        numpy array: Predicted seed length values for new samples.
    """
    elastic_net = ElasticNet(alpha=0.0001, l1_ratio=0.5)
    elastic_net.fit(X_train, y_train)
    return elastic_net.predict(X_new)
