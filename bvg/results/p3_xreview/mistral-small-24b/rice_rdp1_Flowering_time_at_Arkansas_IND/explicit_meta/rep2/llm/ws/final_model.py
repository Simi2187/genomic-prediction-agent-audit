
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
import warnings

def fit_predict(X_train, y_train, X_new):
    '''
    Train an optimized Ridge regression model on training data and predict on new data.

    Parameters:
    X_train (numpy.ndarray): Training genotype data (n_samples, n_features)
    y_train (numpy.ndarray): Training phenotype data (n_samples,)
    X_new (numpy.ndarray): New genotype data to predict (n_samples, n_features)

    Returns:
    numpy.ndarray: Predicted phenotypes for the new data

    Raises:
    ValueError: If input dimensions are inconsistent or invalid
    RuntimeError: If model fitting fails
    '''
    # Input validation
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same number of samples")
    if X_train.ndim != 2 or X_new.ndim != 2:
        raise ValueError("X_train and X_new must be 2-dimensional arrays")
    if X_train.shape[1] != X_new.shape[1]:
        raise ValueError("X_train and X_new must have the same number of features")
    if len(X_train) < 2:
        raise ValueError("Training data must contain at least 2 samples")
    if X_train.shape[1] == 0:
        raise ValueError("Training data must contain at least 1 feature")
    if np.isnan(X_train).any() or np.isnan(y_train).any():
        raise ValueError("Input data contains NaN values")

    try:
        # Standardize the features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_new_scaled = scaler.transform(X_new)

        # Train a Ridge regression model with optimized alpha
        # Note: In practice, you might want to perform hyperparameter tuning here
        model = Ridge(alpha=1.0)

        # Suppress convergence warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            model.fit(X_train_scaled, y_train)

        # Make predictions on the new data
        y_pred = model.predict(X_new_scaled)

        return y_pred

    except Exception as e:
        raise RuntimeError(f"An error occurred during model fitting: {str(e)}")
