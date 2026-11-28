import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.feature_selection import SelectFromModel
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fit a Bayesian Ridge Regression model with feature selection and predict new samples.

    Parameters:
    X_train (numpy.ndarray): Training genotypes.
    y_train (numpy.ndarray): Training phenotypes.
    X_new (numpy.ndarray): New genotypes to predict.

    Returns:
    numpy.ndarray: Predicted phenotypes for the new genotypes.
    """
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    selector = SelectFromModel(BayesianRidge())
    X_train_selected = selector.fit_transform(X_train_scaled, y_train)
    X_new_selected = selector.transform(X_new_scaled)

    bayesian_ridge = BayesianRidge()
    bayesian_ridge.fit(X_train_selected, y_train)
    return bayesian_ridge.predict(X_new_selected)
