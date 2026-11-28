
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
import json
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """
    Fits a ridge regression model to the training data using LOFOCV
    and predicts yield for the new data.

    Args:
        X_train (numpy array): Genotypes of training individuals.
        y_train (numpy array): Yield values for training individuals.
        X_new (numpy array): Genotypes of new individuals to predict.

    Returns:
        tuple: (numpy array of predictions, mean LOFOCV correlation)
    """

    # Perform Leave-One-Family-Out Cross-Validation (LOFOCV)
    families = pd.read_csv("samples.csv")["family"].unique()
    kf = KFold(n_splits=len(families), shuffle=True, random_state=42)
    cv_scores = []

    for train_index, val_index in kf.split(X_train):
        X_train_fold = X_train[train_index]
        y_train_fold = y_train[train_index]
        X_val_fold = X_train[val_index]
        y_val_fold = y_train[val_index]

        # Fit ridge regression model
        model = Ridge(alpha=0.1)  # Regularization parameter (can be tuned)
        model.fit(X_train_fold, y_train_fold)

        # Predict on the validation set
        y_pred_fold = model.predict(X_val_fold)

        # Calculate correlation
        try:
            correlation, _ = pearsonr(y_val_fold, y_pred_fold)
            cv_scores.append(correlation)
        except RuntimeWarning:
            cv_scores.append(0.0)

    # Calculate mean CV score
    mean_cv_correlation = np.mean(cv_scores)

    # Fit model on the entire dataset
    model = Ridge(alpha=0.1)
    model.fit(X_train, y_train)

    # Predict on the new data
    predictions = model.predict(X_new)

    return predictions, mean_cv_correlation
