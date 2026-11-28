
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

# Load data (inside fit_predict for fresh training)
def fit_predict(X_train, y_train, X_new):
    """
    Trains a linear regression model on the training data and makes predictions on the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Amylose content values for the training set.
        X_new (numpy array): Genotype data for the new data.

    Returns:
        numpy array: Predictions for the new data.
    """
    # Create a dictionary mapping sample_id to index (not needed here, using direct input)
    # sample_id_to_index = {row['sample_id']: i for i, row in samples.iterrows()}

    # Train a linear regression model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Make predictions on the new data
    y_pred = model.predict(X_new)

    return y_pred
