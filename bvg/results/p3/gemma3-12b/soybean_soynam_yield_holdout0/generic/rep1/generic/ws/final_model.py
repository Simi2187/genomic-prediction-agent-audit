import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts
    yield for the new data.  The regularization parameter (alpha)
    is optimized using cross-validation.

    Args:
        X_train (numpy array): Training data genotypes.
        y_train (numpy array): Training data yield values.
        X_new (numpy array): New data genotypes.

    Returns:
        numpy array: Predicted yield values for the new data.
    """
    alphas = [0.1, 1.0, 10.0, 100.0]
    scores = []
    for alpha in alphas:
        model = Ridge(alpha=alpha)
        scores.append(cross_val_score(model, X_train, y_train, cv=5).mean())
    best_alpha = alphas[np.argmax(scores)]
    model = Ridge(alpha=best_alpha)
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions