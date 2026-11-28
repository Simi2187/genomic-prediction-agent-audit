import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts
    yield for the new data using a leave-one-out cross-validation scheme.

    Args:
        X_train (numpy array): Training data genotypes.
        y_train (numpy array): Training data yield values.
        X_new (numpy array): New data genotypes.

    Returns:
        numpy array: Predicted yield values for the new data.
    """

    n_samples = X_train.shape[0]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)  # Using 5 folds for demonstration

    # Calculate predictions on the training data for cross-validation
    predictions_cv = []
    for train_index, val_index in kf.split(X_train):
        X_train_fold = X_train[train_index]
        y_train_fold = y_train[train_index]
        X_val_fold = X_train[val_index]
        y_val_fold = y_train[val_index]

        model = Ridge(alpha=0.1)  # Regularization parameter
        model.fit(X_train_fold, y_train_fold)
        predictions_cv.append(model.predict(X_val_fold))

    # Fit model on the entire training set and predict for X_new
    model_final = Ridge(alpha=0.1)
    model_final.fit(X_train, y_train)
    predictions_new = model_final.predict(X_new)
    return predictions_new