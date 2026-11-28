
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge Regression model on the training data and predict the phenotype for new individuals.

    Parameters:
    X_train (numpy.ndarray): Training genotype data of shape (n_individuals, n_markers)
    y_train (numpy.ndarray): Training phenotype data of shape (n_individuals,)
    X_new (numpy.ndarray): New genotype data of shape (n_new_individuals, n_markers)

    Returns:
    numpy.ndarray: Predicted phenotype values for the new individuals
    """
    # Standardize the genotypes
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Initialize and train the Ridge regression model with the best alpha
    model = Ridge(alpha=3237.45754281764)
    model.fit(X_train_scaled, y_train)

    # Make predictions
    predictions = model.predict(X_new_scaled)

    return predictions
