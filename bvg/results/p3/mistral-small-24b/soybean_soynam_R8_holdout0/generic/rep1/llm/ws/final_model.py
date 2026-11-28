
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    \"\"\"Train a Ridge Regression model on X_train, y_train and predict on X_new.

    Parameters:
    X_train (numpy array): Training genotypes
    y_train (numpy array): Training phenotypes
    X_new (numpy array): New genotypes to predict

    Returns:
    numpy array: Predicted phenotypes for X_new
    \"\"\"\
    # Scale the phenotypes
    scaler = StandardScaler()
    y_train_scaled = scaler.fit_transform(y_train.reshape(-1, 1)).flatten()

    # Center and scale the genotypes
    genotypes_scaler = StandardScaler(with_mean=True, with_std=False)
    X_train_scaled = genotypes_scaler.fit_transform(X_train)
    X_new_scaled = genotypes_scaler.transform(X_new)

    # Initialize and train the model
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train_scaled)

    # Make predictions on new data
    predictions_scaled = model.predict(X_new_scaled)

    # Inverse transform the predictions to original scale
    predictions = scaler.inverse_transform(predictions_scaled.reshape(-1, 1)).flatten()

    return predictions
