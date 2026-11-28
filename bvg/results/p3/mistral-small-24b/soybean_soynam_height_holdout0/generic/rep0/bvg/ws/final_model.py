
from sklearn.linear_model import Ridge
import numpy as np

def fit_predict(X_train, y_train, X_new):
    \"\"\"Fit a Ridge Regression model on the training data and predict on new data.

    Parameters:
    X_train (numpy array): Training genotypes, shape (n_samples, n_features)
    y_train (numpy array): Training phenotypes, shape (n_samples,)
    X_new (numpy array): New genotypes to predict, shape (n_new_samples, n_features)

    Returns:
    numpy array: Predicted phenotypes for the new genotypes, shape (n_new_samples,)
    \"\"\"\
    # Center the training phenotypes
    y_train_centered = y_train - np.mean(y_train)

    # Fit the Ridge Regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train_centered)

    # Predict on new data
    y_pred_centered = model.predict(X_new)

    # Recenter the predictions to the original scale
    y_pred = y_pred_centered + np.mean(y_train)

    return y_pred
