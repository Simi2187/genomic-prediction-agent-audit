
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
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
    # Center and scale the training phenotypes and genotypes
    y_train_centered = y_train - np.mean(y_train)
    scaler = StandardScaler(with_mean=False)  # Do not center columns to preserve allele frequencies
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Fit the Ridge Regression model with a tuned alpha
    model = Ridge(alpha=0.1)  # Reduced alpha for better generalization to new crosses
    model.fit(X_train_scaled, y_train_centered)

    # Predict on new data
    y_pred_centered = model.predict(X_new_scaled)

    # Recenter the predictions to the original scale
    y_pred = y_pred_centered + np.mean(y_train)

    return y_pred
