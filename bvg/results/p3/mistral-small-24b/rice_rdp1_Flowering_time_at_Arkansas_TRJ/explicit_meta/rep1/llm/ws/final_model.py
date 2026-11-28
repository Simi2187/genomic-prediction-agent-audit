
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create a pipeline with standardization and Ridge Regression
    pipeline = make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    )

    # Fit the model
    pipeline.fit(X_train.astype(float), y_train)

    # Make predictions
    return pipeline.predict(X_new.astype(float))
