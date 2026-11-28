
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create and fit the model with more appropriate regularization
    # Note: This model is optimized for within-population prediction
    # and may perform poorly on genetically distant populations
    model = make_pipeline(StandardScaler(), Ridge(alpha=100.0))  # Increased alpha for better regularization
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_new)
    return predictions
