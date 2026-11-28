
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_new):
    # Fit a Ridge regression model and predict new samples
    # Parameters: X_train, y_train, X_new as numpy arrays
    # Returns: numpy array of predicted phenotypes

    # Create pipeline with standardization and Ridge regression
    pipeline = Pipeline([
        ('scaler', StandardScaler(with_mean=False)),
        ('ridge', Ridge(alpha=100.0))
    ])

    # Fit pipeline
    pipeline.fit(X_train, y_train)

    # Return predictions
    return pipeline.predict(X_new)
