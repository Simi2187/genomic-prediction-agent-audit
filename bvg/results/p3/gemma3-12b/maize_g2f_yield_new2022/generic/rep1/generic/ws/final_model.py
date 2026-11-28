import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score

def fit_predict(X_train, y_train, X_new):
    """
    Fits a ridge regression model on the training data and predicts
    yield for the new data. Uses cross-validation to find the best alpha.

    Args:
        X_train (numpy array): Genotype data for training samples.
        y_train (numpy array): Yield values for training samples.
        X_new (numpy array): Genotype data for new samples to predict.

    Returns:
        numpy array: Predicted yield values for the new samples.
    """
    alphas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    best_alpha = None
    best_correlation = -1.0

    for alpha in alphas:
        ridge = Ridge(alpha=alpha)
        scores = cross_val_score(ridge, X_train, y_train, cv=5, scoring='pearson')
        correlation = np.mean(scores)

        if correlation > best_correlation:
            best_correlation = correlation
            best_alpha = alpha

    ridge = Ridge(alpha=best_alpha)
    ridge.fit(X_train, y_train)
    return ridge.predict(X_new)
