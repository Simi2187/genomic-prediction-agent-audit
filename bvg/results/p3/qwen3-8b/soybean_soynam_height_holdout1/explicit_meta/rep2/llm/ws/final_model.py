
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import pearsonr

def fit_predict(X_train, y_train, X_new):
    # Create a genomic relationship matrix (GRM)
    n_samples, n_markers = X_train.shape
    X_train_grm = np.dot(X_train, X_train.T) / n_markers
    
    # Add intercept and fit linear regression
    X_train_grm_with_intercept = np.hstack([np.ones((n_samples, 1)), X_train_grm])
    model = LinearRegression()
    model.fit(X_train_grm_with_intercept, y_train)
    
    # Predict on new data
    n_new_samples, _ = X_new.shape
    X_new_grm = np.dot(X_new, X_train.T) / n_markers
    X_new_grm_with_intercept = np.hstack([np.ones((n_new_samples, 1)), X_new_grm])
    return model.predict(X_new_grm_with_intercept)
