import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    """Trains a Ridge Regression model on the training data and predicts flowering time for new samples."""
    # Scale the data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)
    # Initialize and train the Ridge model
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    # Make predictions on the new samples
    y_pred = ridge.predict(X_new)
    return y_pred

# WARNING: This model has not been validated for cross-population prediction.
# Use with caution and perform proper cross-validation before deployment.
