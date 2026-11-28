
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge Regression model on the training data and predicts
    flowering time for new samples.

    Args:
        X_train (numpy array): Genotypes of training samples.
        y_train (numpy array): Flowering time at Arkansas for training samples.
        X_new (numpy array): Genotypes of new samples to predict for.

    Returns:
        numpy array: Predicted flowering times for new samples.
    """

    alpha_range = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1]
    grid_search = GridSearchCV(Ridge(), {'alpha': alpha_range}, cv=5, scoring='r2', verbose=0)
    grid_search.fit(X_train, y_train)
    best_alpha = grid_search.best_params_['alpha']

    model = Ridge(alpha=best_alpha)
    model.fit(X_train, y_train)
    return model.predict(X_new)
