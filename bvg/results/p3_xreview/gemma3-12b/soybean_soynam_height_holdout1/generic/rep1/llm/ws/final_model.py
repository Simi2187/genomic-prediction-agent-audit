import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

# Load the saved model
with open('final_model.pkl', 'rb') as f:
    scaler, pca, model = pickle.load(f)

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge Regression model on the training data and predicts
    on the new data.

    Args:
        X_train (numpy array): Training data features (genotypes).
        y_train (numpy array): Training data target variable (height).
        X_new (numpy array): New data features (genotypes) to predict on.

    Returns:
        numpy array: Predictions for the new data.
    """

    # Scale the data
    X_train = scaler.transform(X_train)
    X_new = scaler.transform(X_new)

    # Apply PCA
    X_train = pca.transform(X_train)
    X_new = pca.transform(X_new)

    # Train the Ridge Regression model
    model.fit(X_train, y_train)

    # Make predictions on the new data
    y_pred = model.predict(X_new)

    return y_pred
